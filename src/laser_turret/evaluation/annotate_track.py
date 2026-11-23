from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .tracking_metrics import load_target_samples

WINDOW_NAME = "Laser Turret - Ground Truth"


def _sample_frames(samples: list[dict[str, Any]], every: int, maximum: int) -> list[dict[str, Any]]:
    if every < 1:
        raise ValueError("--every must be at least one")
    selected = samples[::every]
    if samples and (not selected or selected[-1]["frame_id"] != samples[-1]["frame_id"]):
        selected.append(samples[-1])
    if maximum > 0 and len(selected) > maximum:
        if maximum == 1:
            return [selected[len(selected) // 2]]
        indexes = [round(index * (len(selected) - 1) / (maximum - 1)) for index in range(maximum)]
        selected = [selected[index] for index in indexes]
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manually annotate sampled frames without displaying tracker output."
    )
    parser.add_argument("session", type=Path)
    parser.add_argument("--every", type=int, default=60, help="sample every N tracked frames")
    parser.add_argument("--max-frames", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session = args.session
    tracks_path = session / "tracks.jsonl"
    video_path = session / "capture.mp4"
    output_path = session / "ground_truth.jsonl"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing annotations: {output_path}")

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for annotation") from error

    samples = load_target_samples(tracks_path)
    selected = _sample_frames(samples, args.every, args.max_frames)
    if not selected:
        raise ValueError("session contains no target samples to annotate")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open session video: {video_path}")

    annotations: list[dict[str, Any]] = []
    try:
        for index, sample in enumerate(selected, 1):
            frame_id = int(sample["frame_id"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"could not read video frame {frame_id}")
            cv2.putText(
                frame,
                f"Ground truth {index}/{len(selected)} - tightly box the {sample['label']}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                4,
            )
            cv2.putText(
                frame,
                f"Ground truth {index}/{len(selected)} - tightly box the {sample['label']}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            selection = cv2.selectROI(
                WINDOW_NAME, frame, showCrosshair=True, fromCenter=False
            )
            if selection[2] <= 0 or selection[3] <= 0:
                print(f"skipped frame {frame_id}")
                continue
            x, y, width, height = (float(value) for value in selection)
            annotations.append(
                {
                    "event": "ground_truth",
                    "frame_id": frame_id,
                    "timestamp_s": float(sample["timestamp_s"]),
                    "label": sample["label"],
                    "bbox": {"x": x, "y": y, "width": width, "height": height},
                }
            )
            print(f"annotated frame {frame_id} ({index}/{len(selected)})")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if not annotations:
        raise RuntimeError("no frames were annotated; ground truth was not written")
    with output_path.open("x", encoding="utf-8") as stream:
        for annotation in annotations:
            stream.write(json.dumps(annotation, sort_keys=True) + "\n")
    print(f"saved {len(annotations)} annotations: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
