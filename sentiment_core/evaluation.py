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