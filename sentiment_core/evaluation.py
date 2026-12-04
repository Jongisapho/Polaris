import numpy as np

from dataclasses import dataclass

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sentiment_core.labels import LABELS

LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    macro_f1: float
    macro_recall: float
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]

def evaluate_predictions(y_true: list[int], y_pred: list[int]) -> EvaluationResult:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Cannot evaluate an empty list of predictions.")

    class_ids = list(range(len(LABELS)))
    valid = set(class_ids)
    if not set(y_true) <= valid or not set(y_pred) <= valid:
        raise ValueError(f"Labels and predictions must be class ids 0..{len(LABELS) - 1}.")

    precision_raw, recall_raw, f1_raw, support_raw = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0
    )

    precision = np.asarray(precision_raw, dtype=float)
    recall = np.asarray(recall_raw, dtype=float)
    f1 = np.asarray(f1_raw, dtype=float)
    support = np.asarray(support_raw, dtype=int)

    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    }

    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1.mean()),
        macro_recall=float(recall.mean()),
        per_class=per_class,
        confusion=confusion_matrix(y_true, y_pred, labels=class_ids).tolist(),
    )

@dataclass(frozen=True)
class BootstrapComparison:
    interval_a: tuple[float, float]
    interval_b: tuple[float, float]
    difference_interval: tuple[float, float]
    share_a_better: float


def _confusion_counts(truth: np.ndarray, predicted: np.ndarray, n_classes: int) -> np.ndarray:
    flat = np.bincount(truth * n_classes + predicted, minlength=n_classes * n_classes)
    return flat.reshape(n_classes, n_classes)


def macro_f1_from_confusion(confusion: np.ndarray) -> float:
    true_positives = np.diag(confusion).astype(float)
    denominator = (confusion.sum(axis=0) + confusion.sum(axis=1)).astype(float)
    f1 = np.divide(
        2 * true_positives,
        denominator,
        out=np.zeros_like(true_positives),
        where=denominator > 0,
    )
    return float(f1.mean())


def bootstrap_macro_f1(
    y_true: list[int],
    preds_a: list[int],
    preds_b: list[int],
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapComparison:
    n_classes = len(LABELS)

    if not (len(y_true) == len(preds_a) == len(preds_b)):
        raise ValueError("y_true and both prediction lists must have the same length.")
    if not y_true:
        raise ValueError("Cannot bootstrap an empty list of predictions.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1.")

    truth, a, b = (np.asarray(values, dtype=int) for values in (y_true, preds_a, preds_b))
    for values in (truth, a, b):
        if values.min() < 0 or values.max() >= n_classes:
            raise ValueError(f"Labels and predictions must be class ids 0..{n_classes - 1}.")

    rng = np.random.default_rng(seed)
    scores_a = np.empty(n_resamples)
    scores_b = np.empty(n_resamples)
    for i in range(n_resamples):
        picked = rng.integers(0, len(truth), size=len(truth))
        scores_a[i] = macro_f1_from_confusion(_confusion_counts(truth[picked], a[picked], n_classes))
        scores_b[i] = macro_f1_from_confusion(_confusion_counts(truth[picked], b[picked], n_classes))

    tail = (1 - confidence) / 2

    def interval(values: np.ndarray) -> tuple[float, float]:
        return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))

    difference = scores_a - scores_b
    return BootstrapComparison(
        interval_a=interval(scores_a),
        interval_b=interval(scores_b),
        difference_interval=interval(difference),
        share_a_better=float((difference > 0).mean()),
    )