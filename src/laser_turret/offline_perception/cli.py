"""Command line for the offline perception study.

    laser-turret-offline-perception add-session runs/live_tracking/<session> \\
        --manifest data/processed/<dataset>/manifest.json --split test \\
        --provenance "..." --consent "..." --dataset-id <dataset>
    laser-turret-offline-perception run --manifest data/processed/<dataset>/manifest.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import load_config
from .datasets import (
    SPLITS,
    load_manifest,
    session_from_live_recording,
    write_manifest,
)
from .runner import BACKEND_NAMES, build_backend, run_experiment

DEFAULT_CONFIG = Path("config/yolo_world_offline.toml")
NOTICE = "Offline recorded-video analysis: no camera, controller, or hardware access."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laser-turret-offline-perception",
        description="Compare the CSRT baseline with YOLO-World on recorded benign-object video.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add-session", help="add a recorded live-tracking session")
    add.add_argument("session", type=Path, help="runs/live_tracking/<session> directory")
    add.add_argument("--manifest", type=Path, required=True)
    add.add_argument("--split", choices=SPLITS, required=True)
    add.add_argument("--provenance", required=True, help="who recorded it, where, and when")
    add.add_argument(
        "--consent", required=True, help="consent/privacy note; people are never target data"
    )
    add.add_argument("--dataset-id", help="required when the manifest does not exist yet")
    add.add_argument("--session-id", help="defaults to the session directory name")
    add.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    run = commands.add_parser("run", help="run backends over a manifest and write a report")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument(
        "--backend",
        action="append",
        choices=BACKEND_NAMES,
        help="repeat to select several; default runs every backend",
    )
    run.add_argument("--split", choices=SPLITS, help="only run sessions from this split")
    run.add_argument("--output", type=Path, help="default: <output_root>/<timestamp>_<dataset>")
    run.add_argument("--max-frames", type=int, help="override max_frames_per_session")
    run.add_argument("--annotated-video", action="store_true", help="also write overlay videos")
    return parser


def _add_session(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.manifest.exists():
        manifest = load_manifest(args.manifest, config.allowed_labels)
        dataset_id = manifest.dataset_id
        sessions = list(manifest.sessions)
    else:
        if not args.dataset_id:
            raise SystemExit("--dataset-id is required when creating a new manifest")
        dataset_id = args.dataset_id
        sessions = []
    session = session_from_live_recording(
        args.session,
        split=args.split,
        provenance=args.provenance,
        consent=args.consent,
        allowed_labels=config.allowed_labels,
        session_id=args.session_id,
    )
    if any(existing.session_id == session.session_id for existing in sessions):
        raise SystemExit(f"session {session.session_id} is already in {args.manifest}")
    write_manifest(args.manifest, dataset_id, [*sessions, session])
    print(
        f"added {session.session_id} ({session.label}, {session.split}, prompt frame "
        f"{session.prompt.frame_index}, ground truth: "
        f"{'yes' if session.ground_truth_path else 'none'}) to {args.manifest}"
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.max_frames is not None:
        config = replace(config, max_frames_per_session=args.max_frames or None)
    manifest = load_manifest(args.manifest, config.allowed_labels)
    names = list(dict.fromkeys(args.backend or BACKEND_NAMES))
    print(NOTICE)
    backends = {name: build_backend(name, config) for name in names}
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S")
    output_dir = args.output or config.output_root / f"{stamp}_{manifest.dataset_id}"
    result = run_experiment(
        manifest=manifest,
        config=config,
        backends=backends,
        output_dir=output_dir,
        split=args.split,
        annotated_video=args.annotated_video,
    )
    for summary in result.summaries:
        coverage = summary.annotation_coverage
        median_iou = summary.bbox_iou.median
        print(
            f"{summary.split:>10} {summary.backend:>10}: {summary.evaluated_frames} scored frames, "
            f"coverage {'n/a' if coverage is None else f'{coverage:.3f}'}, "
            f"median box IoU {'n/a' if median_iou is None else f'{median_iou:.3f}'}"
        )
    print(f"report: {result.output_dir / 'report.md'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "add-session":
        return _add_session(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
