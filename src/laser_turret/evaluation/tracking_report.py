from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .tracking_metrics import (
    TrackingEvaluation,
    evaluate_tracking,
    load_ground_truth,
    load_target_samples,
)


def _number(value: float | None, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.2f}{suffix}"


def format_report(report: TrackingEvaluation) -> str:
    return "\n".join(
        [
            (
                f"samples: {report.samples} ({report.tracked_samples} tracked, "
                f"{report.lost_samples} lost)"
            ),
            f"duration: {report.duration_s:.3f} s",
            f"effective sample rate: {_number(report.effective_sample_fps, ' fps')}",
            f"active median-interval rate: {_number(report.median_interval_fps, ' fps')}",
            f"loss events: {report.loss_events}",
            (
                f"manual reacquisitions: {report.reacquisition_events}, "
                f"median {_number(report.reacquisition_time_ms.median, ' ms')}"
            ),
            (
                "processing latency: "
                f"median {_number(report.processing_latency_ms.median, ' ms')}, "
                f"p95 {_number(report.processing_latency_ms.p95, ' ms')}, "
                f"max {_number(report.processing_latency_ms.maximum, ' ms')}"
            ),
            (
                "Kalman-to-measurement offset: "
                f"median {_number(report.filter_offset_px.median, ' px')}, "
                f"p95 {_number(report.filter_offset_px.p95, ' px')}"
            ),
            (
                "immediate-aim offset: "
                f"median {_number(report.aim_offset_px.median, ' px')}, "
                f"p95 {_number(report.aim_offset_px.p95, ' px')}"
            ),
            (
                f"best estimated Kalman lag: {report.best_filter_lag_frames} frames / "
                f"{_number(report.best_filter_lag_ms, ' ms')}"
            ),
            f"ground-truth frames: {report.ground_truth_frames}",
            (
                "true aim-center error: "
                f"median {_number(report.aim_center_error_px.median, ' px')}, "
                f"p95 {_number(report.aim_center_error_px.p95, ' px')}"
            ),
            (
                "true bounding-box IoU: "
                f"median {_number(report.bbox_iou.median)}, "
                f"success@0.50 {_number(report.bbox_success_rate_iou_50, '')}"
            ),
            (
                f"stationary jitter ({report.stationary_window_s:.1f} s, "
                f"{report.stationary_samples} samples): aim median "
                f"{_number(report.stationary_aim_jitter_px.median, ' px')}, "
                f"p95 {_number(report.stationary_aim_jitter_px.p95, ' px')}; "
                f"filtered median {_number(report.stationary_filtered_jitter_px.median, ' px')}, "
                f"p95 {_number(report.stationary_filtered_jitter_px.p95, ' px')}"
            ),
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one saved live-tracking session.")
    parser.add_argument("session", type=Path, help="session directory or tracks.jsonl path")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="ground_truth.jsonl path; defaults to the session file when present",
    )
    parser.add_argument(
        "--stationary-seconds",
        type=float,
        default=0.0,
        help="treat the first N tracked seconds as a physically stationary jitter window",
    )
    parser.add_argument("--no-write", action="store_true", help="do not create evaluation.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session = args.session
    tracks_path = session if session.name.endswith(".jsonl") else session / "tracks.jsonl"
    default_ground_truth = tracks_path.parent / "ground_truth.jsonl"
    ground_truth_path = args.ground_truth or (
        default_ground_truth if default_ground_truth.exists() else None
    )
    ground_truth = load_ground_truth(ground_truth_path) if ground_truth_path else None
    report = evaluate_tracking(
        load_target_samples(tracks_path),
        ground_truth,
        stationary_window_s=args.stationary_seconds,
    )
    print(format_report(report))
    if not args.no_write:
        output = tracks_path.parent / "evaluation.json"
        output.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
        print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
