from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .drift_dataset import load_drift_labels, load_events, select_drift_annotation_frames

WINDOW_NAME = "Laser Turret - Drift Labels"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Label recorded tracker boxes as GOOD, DRIFT, or UNCERTAIN."
    )
    parser.add_argument("session", type=Path)
    parser.add_argument("--every", type=int, default=6)
    parser.add_argument("--context-observations", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=180)
    return parser


def _draw_text(cv2: Any, frame: Any, text: str, row: int) -> None:
    y = 32 + row * 28
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session = args.session
    tracks_path = session / "tracks.jsonl"
    video_path = session / "capture.mp4"
    output_path = session / "drift_labels.jsonl"
    existing_labels = load_drift_labels(output_path) if output_path.exists() else {}
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for drift annotation") from error

    events = load_events(tracks_path)
    frame_ids = select_drift_annotation_frames(
        events,
        every=args.every,
        context_observations=args.context_observations,
        maximum=args.max_frames,
    )
    frame_ids = [frame_id for frame_id in frame_ids if frame_id not in existing_labels]
    if not frame_ids:
        if existing_labels:
            print(f"all selected frames are already labeled: {output_path}")
            return 0
        raise ValueError("session has no appearance_observation events; record it with current tracker")
    samples = {
        int(event["frame_id"]): event
        for event in events
        if event.get("event") == "target_sample" and event.get("bbox") is not None
    }
    observations = {
        int(event["frame_id"]): event
        for event in events
        if event.get("event") == "appearance_observation"
    }
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open session video: {video_path}")

    annotations: list[dict[str, object]] = []
    try:
        for index, frame_id in enumerate(frame_ids, 1):
            sample = samples.get(frame_id)
            observation = observations.get(frame_id)
            if sample is None or observation is None:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"could not read video frame {frame_id}")
            bbox = sample["bbox"]
            x, y, width, height = (round(float(bbox[key])) for key in ("x", "y", "width", "height"))
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 255), 3)
            _draw_text(cv2, frame, f"Frame {frame_id} ({index}/{len(frame_ids)})", 0)
            _draw_text(
                cv2,
                frame,
                f"score={float(observation['score']):.3f}  G=good D=drift U=uncertain Q=save/quit",
                1,
            )
            _draw_text(cv2, frame, "Judge the yellow TRACKER box, not the object class.", 2)
            cv2.imshow(WINDOW_NAME, frame)
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("g"), ord("d"), ord("u"), ord("q"), 27):
                    break
            if key in (ord("q"), 27):
                break
            label = {ord("g"): "good", ord("d"): "drift", ord("u"): "uncertain"}[key]
            annotations.append(
                {
                    "event": "drift_label",
                    "frame_id": frame_id,
                    "timestamp_s": float(observation["timestamp_s"]),
                    "label": label,
                }
            )
            print(f"{frame_id}: {label}")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if not annotations:
        raise RuntimeError("no frames were labeled; drift_labels.jsonl was not written")
    mode = "a" if output_path.exists() else "x"
    with output_path.open(mode, encoding="utf-8") as stream:
        for annotation in annotations:
            stream.write(json.dumps(annotation, sort_keys=True) + "\n")
    print(f"saved {len(annotations)} labels: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
