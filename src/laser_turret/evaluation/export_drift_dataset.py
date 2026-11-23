from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .drift_dataset import (
    FEATURE_NAMES,
    assign_session_splits,
    build_session_examples,
    dataset_sha256,
    load_drift_labels,
    write_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export labeled session telemetry as a session-split drift dataset."
    )
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=530)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session_labels = {}
    for session in args.sessions:
        labels_path = session / "drift_labels.jsonl"
        if not labels_path.exists():
            raise FileNotFoundError(f"missing drift labels: {labels_path}")
        session_labels[session.name] = {
            label
            for value in load_drift_labels(labels_path).values()
            if (label := {"good": 0, "drift": 1}.get(value)) is not None
        }
    assignments = assign_session_splits(
        (session.name for session in args.sessions),
        args.seed,
        session_labels=session_labels,
    )
    examples = []
    for session in args.sessions:
        labels_path = session / "drift_labels.jsonl"
        examples.extend(
            build_session_examples(
                session,
                split=assignments[session.name],
                labels_path=labels_path,
            )
        )
    if not examples:
        raise ValueError("no labeled appearance observations were exported")
    write_dataset(args.output, examples)
    counts = Counter((example.split, example.label) for example in examples)
    manifest = {
        "dataset": args.output.name,
        "sha256": dataset_sha256(args.output),
        "seed": args.seed,
        "feature_names": FEATURE_NAMES,
        "label_meaning": {"0": "good", "1": "drift", "-1": "uncertain/excluded"},
        "session_splits": assignments,
        "counts": {f"{split}:{label}": count for (split, label), count in sorted(counts.items())},
        "source_sessions": [str(session.resolve()) for session in args.sessions],
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"saved {len(examples)} examples: {args.output}")
    print(f"saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
