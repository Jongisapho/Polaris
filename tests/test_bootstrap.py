import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from sentiment_core.evaluation import (
    bootstrap_macro_f1,
    evaluate_predictions,
    macro_f1_from_confusion,
)


def make_labels(n: int, seed: int = 1) -> list[int]:
    return np.random.default_rng(seed).integers(0, 3, size=n).tolist()


def noisy_predictions(y_true: list[int], accuracy: float, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    wrong = rng.random(len(y_true)) > accuracy
    other_class = (np.asarray(y_true) + rng.integers(1, 3, size=len(y_true))) % 3
    return np.where(wrong, other_class, y_true).tolist()


def test_fast_macro_f1_matches_the_main_evaluation():
    y_true = make_labels(300)
    y_pred = noisy_predictions(y_true, accuracy=0.6, seed=2)

    confusion = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    assert macro_f1_from_confusion(confusion) == pytest.approx(
        evaluate_predictions(y_true, y_pred).macro_f1
    )


def test_identical_models_have_no_difference():
    y_true = make_labels(200)
    y_pred = noisy_predictions(y_true, accuracy=0.7, seed=3)

    result = bootstrap_macro_f1(y_true, y_pred, y_pred, n_resamples=200)

    assert result.difference_interval == (0.0, 0.0)
    assert result.share_a_better == 0.0


def test_a_perfect_model_clearly_beats_always_neutral():
    y_true = make_labels(200)

    result = bootstrap_macro_f1(y_true, y_true, [1] * 200, n_resamples=200)

    assert result.interval_a == (1.0, 1.0)
    assert result.difference_interval[0] > 0
    assert result.share_a_better == 1.0


def test_same_seed_gives_the_same_result():
    y_true = make_labels(200)
    a = noisy_predictions(y_true, accuracy=0.7, seed=4)
    b = noisy_predictions(y_true, accuracy=0.5, seed=5)

    first = bootstrap_macro_f1(y_true, a, b, n_resamples=200, seed=7)
    second = bootstrap_macro_f1(y_true, a, b, n_resamples=200, seed=7)

    assert first == second


def test_interval_contains_the_point_estimate():
    y_true = make_labels(500)
    y_pred = noisy_predictions(y_true, accuracy=0.6, seed=6)
    point = evaluate_predictions(y_true, y_pred).macro_f1

    low, high = bootstrap_macro_f1(y_true, y_pred, y_pred, n_resamples=500).interval_a

    assert low <= point <= high


def test_more_data_gives_a_narrower_interval():
    widths = []
    for n in (200, 2000):
        y_true = make_labels(n, seed=8)
        y_pred = noisy_predictions(y_true, accuracy=0.6, seed=9)
        low, high = bootstrap_macro_f1(y_true, y_pred, y_pred, n_resamples=500).interval_a
        widths.append(high - low)

    assert widths[1] < widths[0]


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        bootstrap_macro_f1([0, 1], [0], [0, 1])


def test_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        bootstrap_macro_f1([], [], [])


def test_rejects_ids_outside_the_label_range():
    with pytest.raises(ValueError, match="class ids"):
        bootstrap_macro_f1([0, 1], [0, 3], [0, 1])


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_rejects_a_bad_confidence_level(confidence):
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_macro_f1([0, 1], [0, 1], [0, 1], confidence=confidence)