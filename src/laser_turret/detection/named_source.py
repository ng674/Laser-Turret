"""Name-addressed C920 capture on macOS and paced, hardware-free video replay.

FFmpeg owns capture; a reader continuously drains it into a latest-frame mailbox.
Slow inference cannot accumulate an unbounded queue of stale images. Receipt
timestamps are not exposure timestamps and are labelled as such.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from time import monotonic

import numpy as np

from .frame_source import FramePacket


def select_camera_name(requested: str, names: list[str]) -> str:
    matches = [name for name in names if name.casefold() == requested.casefold()]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one video camera named {requested!r}; found {names}. "
            "Reconnect the C920 or select an explicit verified camera index."
        )
    return matches[0]


def macos_camera_name(requested: str) -> str:
    result = subprocess.run(
        ["system_profiler", "SPCameraDataType", "-json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    names = [item["_name"] for item in json.loads(result.stdout).get("SPCameraDataType", [])]
    return select_camera_name(requested, names)


class LatestFrameSource:
    def __init__(
        self,
        *,
        width: int,
        height: int,
        fps: float,
        camera_name: str | None = None,
        video: Path | None = None,
    ) -> None:
        if (camera_name is None) == (video is None):
            raise ValueError("Select exactly one named camera or video file")
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("Named camera/replay needs ffmpeg; no camera-index fallback is made")
        self.width, self.height, self.fps = width, height, fps
        self.camera_name, self.video = camera_name, video
        self.frames_read = 0
        self.dropped_frames = 0
        self.started = monotonic()
        self._closed = threading.Event()
        self._ended = threading.Event()
        self._latest: queue.Queue[FramePacket] = queue.Queue(maxsize=1)
        args = [executable, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if camera_name is not None:
            selected = macos_camera_name(camera_name)
            args += [
                "-f",
                "avfoundation",
                "-pixel_format",
                "nv12",
                "-framerate",
                str(fps),
                "-video_size",
                f"{width}x{height}",
                "-i",
                f"{selected}:none",
            ]
        else:
            if not video.is_file():
                raise FileNotFoundError(video)
            args += ["-re", "-i", str(video)]
        args += [
            "-an",
            "-sn",
            "-vf",
            f"scale={width}:{height}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._thread = threading.Thread(target=self._read_frames, daemon=True)
        self._thread.start()

    def _read_frames(self) -> None:
        size = self.width * self.height * 3
        frame_id = 0
        try:
            while not self._closed.is_set():
                raw = bytearray()
                while len(raw) < size and not self._closed.is_set():
                    chunk = self.process.stdout.read(size - len(raw))
                    if not chunk:
                        return
                    raw.extend(chunk)
                if len(raw) != size:
                    return
                received = monotonic()
                image = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
                packet = FramePacket(frame_id, received - self.started, received, image)
                frame_id += 1
                try:
                    self._latest.put_nowait(packet)
                except queue.Full:
                    try:
                        self._latest.get_nowait()
                    except queue.Empty:
                        pass
                    self.dropped_frames += 1
                    self._latest.put_nowait(packet)
        finally:
            self._ended.set()

    def read(self) -> FramePacket | None:
        try:
            packet = self._latest.get(timeout=1)
            self.frames_read += 1
            return packet
        except queue.Empty:
            if self._ended.is_set() and self.process.poll() not in (None, 0):
                error = self.process.stderr.read().decode(errors="replace")[-1000:]
                raise RuntimeError(f"Named capture failed: {error}")
            return None

    def close(self) -> None:
        self._closed.set()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self._thread.join(timeout=2)
        self.process.stdout.close()
        self.process.stderr.close()

    @property
    def exhausted(self) -> bool:
        return self.video is not None and self._ended.is_set() and self._latest.empty()

    def describe(self) -> dict:
        return {
            "backend": "ffmpeg-avfoundation-named" if self.camera_name else "paced-video-replay",
            "camera_name": self.camera_name,
            "video": None if self.video is None else str(self.video),
            "requested_mode": [self.width, self.height, self.fps],
            "mailbox_frames": 1,
            "dropped_frames": self.dropped_frames,
            "timestamp": "monotonic time after receipt, not measured exposure time",
        }
