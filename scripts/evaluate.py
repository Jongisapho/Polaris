""" Evaluate the models on one split and save the results.

Validation is the default. The test split is locked: only used when --final is passed,
and it should be run once, after every decision is made.

"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from sentiment_core.data import load_splits
from sentiment_core.evaluation import (
    LABEL_TO_ID,
    BootstrapComparison,
    EvaluationResult,
    bootstrap_macro_f1,
    evaluate_predictions,
)
from sentiment_core.labels import LABELS
from sentiment_core.models import SentimentModel, BiLSTMSentimentModel, VaderSentimentModel

DEFAULT_CHECKPOINT = "checkpoints/baseline"
RESULTS_DIR = Path("results")
NEUTRAL_ID = LABEL_TO_ID["neutral"]

N_RESAMPLES = 2000

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--final", action="store_true", help="required to use the test split")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    return parser.parse_args()

def predict_ids(model: SentimentModel, texts: list[str]) -> list[int]:
    return [LABEL_TO_ID[label] for label, _ in model.predict_batch(texts)]

def print_table(split: str, count: int, results: dict[str, EvaluationResult]) -> None:
    print(f"\nSplit: {split} ({count} texts)\n")
    header = f"{'model':<16}{'accuracy':>10}{'macro-F1':>10}{'macro-rec':>11}"
    header += "".join(f"{'F1 ' + label[:3]:>10}" for label in LABELS)
    print(header)
    for name, r in results.items():
        row = f"{name:<16}{r.accuracy:>10.3f}{r.macro_f1:>10.3f}{r.macro_recall:>11.3f}"
        row += "".join(f"{r.per_class[label]['f1']:>10.3f}" for label in LABELS)
        print(row)


def print_confusions(results: dict[str, EvaluationResult]) -> None:
    short = [label[:3] for label in LABELS]
    for name, r in results.items():
        print(f"\n{name}: rows = true label, columns = predicted")
        print(" " * 6 + "".join(f"{s:>8}" for s in short))
        for s, row in zip(short, r.confusion):
            print(f"{s:<6}" + "".join(f"{v:>8}" for v in row))

def print_bootstrap(comparison: BootstrapComparison) -> None:
    low_a, high_a = comparison.interval_a
    low_b, high_b = comparison.interval_b
    low_d, high_d = comparison.difference_interval
    print(f"\nMacro-F1, 95% bootstrap intervals ({N_RESAMPLES} resamples of the tweets)")
    print(f"  bilstm           {low_a:.3f} to {high_a:.3f}")
    print(f"  vader            {low_b:.3f} to {high_b:.3f}")
    print(f"  bilstm - vader   {low_d:+.3f} to {high_d:+.3f}")
    print(f"  bilstm ahead in {comparison.share_a_better:.1%} of resamples")


def save(
    split: str,
    count: int,
    checkpoint: str,
    results: dict[str, EvaluationResult],
    comparison: BootstrapComparison,
) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"eval_{split}.json"
    payload = {
        "split": split,
        "num_texts": count,
        "checkpoint": checkpoint,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": {name: asdict(r) for name, r in results.items()},
        "bootstrap": {
            "model_a": "bilstm",
            "model_b": "vader",
            "n_resamples": N_RESAMPLES,
            **asdict(comparison),
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")

def main() -> None:
    args = parse_args()

    if args.split == "test" and not args.final:
        raise SystemExit(
            "The test split is locked. Use it once, after all decisions are made:\n"
            "  python -m scripts.evaluate --split test --final"
        )

    _, validation, test = load_splits()
    texts, labels = validation if args.split == "validation" else test

    models: dict[str, SentimentModel] = {
        "vader": VaderSentimentModel(),
        "bilstm": BiLSTMSentimentModel.from_checkpoint(args.checkpoint),
    }

    predictions: dict[str, list[int]] = {}
    results: dict[str, EvaluationResult] = {}
    for name, model in models.items():
        started = time.perf_counter()
        predictions[name] = predict_ids(model, texts)
        print(f"{name}: scored {len(texts)} texts in {time.perf_counter() - started:.1f}s")
        results[name] = evaluate_predictions(labels, predictions[name])

    results["always_neutral"] = evaluate_predictions(labels, [NEUTRAL_ID] * len(labels))

    comparison = bootstrap_macro_f1(
        labels, predictions["bilstm"], predictions["vader"], n_resamples=N_RESAMPLES
    )

    print_table(args.split, len(texts), results)
    print_confusions(results)
    print_bootstrap(comparison)
    save(args.split, len(texts), args.checkpoint, results, comparison)



if __name__ == "__main__":
    main()