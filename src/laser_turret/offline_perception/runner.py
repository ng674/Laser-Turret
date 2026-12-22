"""Offline comparison runner: the only component that knows which backends run.

For every manifest session and backend it decodes the recording from the prompt
frame, runs the backend, writes evaluation-only records and masks under
``runs/offline_perception/<run>/``, scores them against the independent
annotations, and writes ``run.json``, ``evaluation.json``, and ``report.md``.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from .backend import OfflineBackend, describe_error
from .config import OfflineExperimentConfig
from .datasets import (
    GroundTruthFrame,
    RecordingManifest,
    RecordingSession,
    load_annotations,
    sha256_file,
    verify_session_hashes,
)
from .evaluate import BackendSummary, SessionEvaluation, evaluate_session, summarize
from .masks import load_mask_png, save_mask_png
from .records import OfflinePrediction, ProcessingStatus
from .report import evaluation_payload, format_markdown, write_annotated_video
from .video import TIME_BASE, RecordedFrame, recorded_frames

RUN_SCHEMA = "laser_turret.offline_perception.run/v1"
BACKEND_NAMES = ("csrt", "yolo_world")

FrameSource = Callable[[Path, int, int | None], Iterator[RecordedFrame]]
MaskWriter = Callable[[Path, Any], None]
MaskReader = Callable[[Path], Any]


def build_backend(name: str, config: OfflineExperimentConfig) -> OfflineBackend:
    if name == "csrt":
        from .csrt_baseline import CsrtBaseline

        return CsrtBaseline(config.csrt)
    if name == "yolo_world":
        from .yolo_world_backend import YoloWorldBackend

        return YoloWorldBackend(config.yolo_world)
    raise ValueError(f"unknown backend {name!r}; choose from {BACKEND_NAMES}")


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def describe_environment() -> dict[str, object]:
    status = _git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": {"commit": _git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None},
        "packages": {
            name: _package_version(name)
            for name in (
                "numpy",
                "opencv-python",
                "opencv-contrib-python",
                "torch",
                "ultralytics",
            )
        },
        "torch_accelerator": _torch_accelerator_summary(),
    }


def _torch_accelerator_summary() -> dict[str, object] | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    if torch.cuda.is_available():
        return {"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    backend = getattr(torch.backends, "mps", None)
    if backend is not None and backend.is_available():
        return {"device": "Apple Metal Performance Shaders (mps)"}
    return None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class RunResult:
    output_dir: Path
    evaluations: tuple[SessionEvaluation, ...]
    summaries: tuple[BackendSummary, ...]


def _session_frames(
    frame_source: FrameSource,
    session: RecordingSession,
    max_frames: int | None,
    timestamps: dict[int, float],
) -> Iterator[RecordedFrame]:
    source = frame_source(session.video_path, session.prompt.frame_index, max_frames)
    try:
        first = True
        for frame in source:
            if first and frame.frame_index != session.prompt.frame_index:
                raise ValueError(
                    f"{session.video_path}: first decoded frame {frame.frame_index} is not "
                    f"the prompt frame {session.prompt.frame_index}"
                )
            first = False
            timestamps[frame.frame_index] = frame.source_timestamp_s
            yield frame
        if first:
            raise ValueError(
                f"{session.video_path} ends before prompt frame {session.prompt.frame_index}"
            )
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()


def _run_backend(
    *,
    name: str,
    backend: OfflineBackend,
    session: RecordingSession,
    ground_truth: Mapping[int, GroundTruthFrame],
    session_dir: Path,
    config: OfflineExperimentConfig,
    frame_source: FrameSource,
    mask_writer: MaskWriter,
) -> list[OfflinePrediction]:
    session_dir.mkdir(parents=True, exist_ok=False)
    timestamps: dict[int, float] = {}
    frames = _session_frames(frame_source, session, config.max_frames_per_session, timestamps)
    truth_name = session.ground_truth_path.name if session.ground_truth_path else None
    predictions: list[OfflinePrediction] = []
    results = backend.track(frames, session.prompt.bbox, session.label)
    try:
        with (session_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for result in results:
                mask_ref = None
                mask_area = None
                if result.mask is not None and result.status is ProcessingStatus.SUCCESS:
                    mask_ref = f"masks/{result.frame_index:06d}.png"
                    mask_writer(session_dir / mask_ref, result.mask)
                    mask_area = int(result.mask.sum())
                prediction = OfflinePrediction(
                    session_id=session.session_id,
                    frame_index=result.frame_index,
                    source_timestamp_s=timestamps[result.frame_index],
                    backend=name,
                    model_revision=backend.model_revision,
                    status=result.status,
                    processing_duration_s=result.processing_duration_s,
                    bbox=result.bbox,
                    mask_ref=mask_ref,
                    mask_area_px=mask_area,
                    instance_id=result.instance_id,
                    confidence=result.confidence,
                    annotation_ref=(
                        f"{truth_name}#frame_id={result.frame_index}"
                        if truth_name is not None and result.frame_index in ground_truth
                        else None
                    ),
                    error=result.error,
                )
                stream.write(json.dumps(prediction.to_record(), sort_keys=True) + "\n")
                predictions.append(prediction)
    finally:
        close = getattr(results, "close", None)
        if close is not None:
            close()
    return predictions


def run_experiment(
    *,
    manifest: RecordingManifest,
    config: OfflineExperimentConfig,
    backends: Mapping[str, OfflineBackend],
    output_dir: Path,
    split: str | None = None,
    frame_source: FrameSource = recorded_frames,
    mask_writer: MaskWriter = save_mask_png,
    mask_reader: MaskReader = load_mask_png,
    environment: Mapping[str, Any] | None = None,
    annotated_video: bool = False,
) -> RunResult:
    sessions = manifest.select(split)
    if not sessions:
        raise ValueError(f"manifest has no sessions for split {split!r}")
    if not backends:
        raise ValueError("at least one backend is required")
    output_dir.mkdir(parents=True, exist_ok=False)

    run_metadata: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "mode": "OFFLINE_RECORDED_VIDEO",
        "actuation": "none",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "dataset_id": manifest.dataset_id,
        "manifest": str(manifest.path),
        "manifest_sha256": sha256_file(manifest.path),
        "split": split,
        "time_base": TIME_BASE,
        "config": config.to_dict(),
        "environment": dict(environment) if environment is not None else describe_environment(),
        "backends": {name: backend.describe() for name, backend in backends.items()},
        "sessions": [
            {
                "session_id": session.session_id,
                "split": session.split,
                "label": session.label,
                "prompt_frame_index": session.prompt.frame_index,
                "video_sha256": session.video_sha256,
                "ground_truth_sha256": session.ground_truth_sha256,
            }
            for session in sessions
        ],
    }
    run_path = output_dir / "run.json"
    _write_json(run_path, run_metadata)

    evaluations: list[SessionEvaluation] = []
    try:
        for session in sessions:
            if config.verify_hashes:
                verify_session_hashes(session)
            ground_truth = (
                load_annotations(session.ground_truth_path) if session.ground_truth_path else {}
            )
            last_frame_index = (
                session.prompt.frame_index + config.max_frames_per_session - 1
                if config.max_frames_per_session is not None
                else None
            )
            session_predictions: dict[str, dict[int, OfflinePrediction]] = {}
            for name, backend in backends.items():
                session_dir = output_dir / name / session.session_id
                predictions = _run_backend(
                    name=name,
                    backend=backend,
                    session=session,
                    ground_truth=ground_truth,
                    session_dir=session_dir,
                    config=config,
                    frame_source=frame_source,
                    mask_writer=mask_writer,
                )
                session_predictions[name] = {p.frame_index: p for p in predictions}
                evaluations.append(
                    evaluate_session(
                        session_id=session.session_id,
                        split=session.split,
                        backend=name,
                        produces_masks=backend.produces_masks,
                        predictions=predictions,
                        ground_truth=ground_truth,
                        prompt_frame_index=session.prompt.frame_index,
                        settings=config.evaluation,
                        last_frame_index=last_frame_index,
                        prediction_mask=lambda p, d=session_dir: mask_reader(d / p.mask_ref),
                        truth_mask=lambda truth: mask_reader(truth.mask_path),
                        peak_gpu_memory_bytes=backend.peak_memory_bytes(),
                    )
                )
            if annotated_video:
                write_annotated_video(
                    video_path=session.video_path,
                    output_path=output_dir / "annotated" / f"{session.session_id}.mp4",
                    start_index=session.prompt.frame_index,
                    max_frames=config.max_frames_per_session,
                    predictions=session_predictions,
                    load_prediction_mask=lambda backend_name, p, s=session: mask_reader(
                        output_dir / backend_name / s.session_id / p.mask_ref
                    ),
                    ground_truth=ground_truth,
                )

        summaries = summarize(evaluations)
        _write_json(output_dir / "evaluation.json", evaluation_payload(summaries, evaluations))
        run_metadata["status"] = "completed"
        run_metadata["ended_at"] = datetime.now().astimezone().isoformat()
        (output_dir / "report.md").write_text(
            format_markdown(summaries, evaluations, run_metadata), encoding="utf-8"
        )
        _write_json(run_path, run_metadata)
    except BaseException as error:
        run_metadata["status"] = "failed"
        run_metadata["error"] = describe_error(error)
        run_metadata["ended_at"] = datetime.now().astimezone().isoformat()
        _write_json(run_path, run_metadata)
        raise
    return RunResult(output_dir, tuple(evaluations), tuple(summaries))
