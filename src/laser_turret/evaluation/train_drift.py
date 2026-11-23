from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .drift_dataset import (
    dataset_sha256,
    evaluate_model,
    read_dataset,
    train_logistic_regression,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the interpretable drift logistic-regression baseline."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--l2", type=float, default=0.01)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing model artifact: {args.output}")
    if args.learning_rate <= 0.0 or args.epochs < 1 or args.l2 < 0.0:
        raise ValueError("training hyperparameters must be positive (l2 may be zero)")
    examples = read_dataset(args.dataset)
    labeled = [example for example in examples if example.label >= 0]
    session_ids = sorted({example.session_id for example in labeled})
    splits = {example.split for example in labeled}
    if len(session_ids) < 2 or "train" not in splits or "test" not in splits:
        raise ValueError(
            "training requires at least two labeled sessions with session-level train/test splits"
        )
    model = train_logistic_regression(
        examples,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        l2=args.l2,
    )
    metrics = {
        split: asdict(evaluate_model(model, examples, split))
        for split in ("train", "validation", "test")
    }
    artifact = {
        "model_type": "standardized_logistic_regression",
        "purpose": "offline_drift_evaluation_only",
        "controls_live_tracking": False,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": dataset_sha256(args.dataset),
        "session_ids": session_ids,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "l2": args.l2,
            "class_weight": "balanced",
        },
        "model": model.to_dict(),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"saved model and evaluation report: {args.output}")
    for split, values in metrics.items():
        print(
            f"{split}: n={values['samples']} accuracy={values['accuracy']} "
            f"precision={values['precision']} recall={values['recall']} f1={values['f1']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
