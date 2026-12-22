"""The offline study must stay isolated from live capture, control, and hardware."""

import ast
import os
import subprocess
import sys
import unittest
from dataclasses import fields
from pathlib import Path

from laser_turret.offline_perception.backend import BackendFrameResult
from laser_turret.offline_perception.config import OfflineExperimentConfig
from laser_turret.offline_perception.records import OfflinePrediction
from laser_turret.offline_perception.video import validate_recording_path

SOURCE = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SOURCE / "laser_turret" / "offline_perception"
FORBIDDEN_MODULES = (
    "laser_turret.control",
    "laser_turret.simulation",
    "laser_turret.integration",
    "laser_turret.calibration",
    "laser_turret.detection.live_tracker",
    "laser_turret.detection.frame_source",
    "serial",
    "mujoco",
    "gymnasium",
    "usb",
)
CONTROL_FIELD_FRAGMENTS = (
    "aim",
    "bearing",
    "command",
    "pan",
    "tilt",
    "servo",
    "motor",
    "pwm",
    "serial",
    "hardware",
    "laser",
)


def _forbidden(module: str) -> bool:
    return any(module == name or module.startswith(name + ".") for name in FORBIDDEN_MODULES)


def _imports(path: Path) -> set[str]:
    package_parts = ["laser_turret", "offline_perception"]
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - (node.level - 1)]
                module = ".".join([*base, *(node.module.split(".") if node.module else [])])
            else:
                module = node.module or ""
            modules.add(module)
            modules.update(f"{module}.{alias.name}" for alias in node.names)
    return modules


class OfflineIsolationTests(unittest.TestCase):
    def test_source_does_not_import_live_control_or_hardware_layers(self) -> None:
        sources = sorted(PACKAGE.glob("*.py"))
        self.assertGreater(len(sources), 5)
        for path in sources:
            offending = sorted(module for module in _imports(path) if _forbidden(module))
            with self.subTest(module=path.name):
                self.assertEqual(offending, [])

    def test_importing_every_module_loads_no_forbidden_or_heavy_modules(self) -> None:
        script = (
            "import importlib, pkgutil, sys\n"
            "import laser_turret.offline_perception as package\n"
            "for info in pkgutil.iter_modules(package.__path__):\n"
            "    if info.name != '__main__':\n"
            "        importlib.import_module(f'laser_turret.offline_perception.{info.name}')\n"
            "print('\\n'.join(sorted(sys.modules)))\n"
        )
        environment = {**os.environ, "PYTHONPATH": str(SOURCE), "PYTHONDONTWRITEBYTECODE": "1"}
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=environment,
            timeout=60,
        )
        loaded = set(completed.stdout.split())
        self.assertIn("laser_turret.offline_perception.runner", loaded)
        self.assertEqual(sorted(module for module in loaded if _forbidden(module)), [])
        # Heavy optional dependencies load only when a backend actually runs.
        self.assertEqual(sorted(loaded & {"torch", "transformers", "cv2", "numpy"}), [])

    def test_only_the_recorded_reader_constructs_a_video_capture(self) -> None:
        for path in sorted(PACKAGE.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            with self.subTest(module=path.name):
                for marker in ("CAP_AVFOUNDATION", "CAP_DSHOW", "CAP_V4L", "CAP_MSMF", "CameraSource"):
                    self.assertNotIn(marker, text)
                if path.name != "video.py":
                    self.assertNotIn("VideoCapture(", text)

    def test_recorded_reader_refuses_live_sources(self) -> None:
        for source in (0, 1, True, "0", " 2 ", "rtsp://camera.local/stream", "/dev/video0"):
            with self.subTest(source=source), self.assertRaises((TypeError, ValueError)):
                validate_recording_path(source)
        with self.assertRaises(FileNotFoundError):
            validate_recording_path("missing_recording.mp4")

    def test_records_have_no_aiming_command_or_hardware_fields(self) -> None:
        for record_type in (OfflinePrediction, BackendFrameResult):
            for field in fields(record_type):
                with self.subTest(record=record_type.__name__, field=field.name):
                    self.assertFalse(
                        any(fragment in field.name for fragment in CONTROL_FIELD_FRAGMENTS)
                    )

    def test_outputs_are_kept_apart_from_live_tracking_sessions(self) -> None:
        self.assertEqual(OfflineExperimentConfig().output_root, Path("runs/offline_perception"))


if __name__ == "__main__":
    unittest.main()
