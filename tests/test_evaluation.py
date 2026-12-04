import pytest

from sentiment_core.evaluation import LABEL_TO_ID, evaluate_predictions
from sentiment_core.labels import LABELS

def test_label_ids_match_the_dataset_mapping():
    assert LABEL_TO_ID == {"negative": 0, "neutral": 1, "positive": 2}

def test_perfect_predictions_score_one():
    y= [0, 1, 2, 1, 0]

    result = evaluate_predictions(y, y)

    assert result.accuracy == 1.0
    assert result.macro_f1 == 1.0
    assert result.macro_recall == 1.0
    assert result.confusion == [[2, 0, 0], [0, 2, 0], [0, 0, 1]]

def test_know_example_matches_hand_calculation():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    result = evaluate_predictions(y_true, y_pred)

    assert result.accuracy == pytest.approx(4 / 6)
    assert result.macro_recall == pytest.approx(2 / 3)
    assert result.macro_f1 == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert result.per_class["neutral"]["precision"] == pytest.approx(2 / 3)
    assert result.confusion == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]

def test_always_neutral_has_decent_accuracy_but_low_macro_f1():
    y_true = [0] * 2 + [1] * 5 + [2] * 3
    y_pred = [1] * 10

    result = evaluate_predictions(y_true, y_pred)

    assert result.accuracy == pytest.approx(0.5)
    assert result.macro_f1 == pytest.approx(2 / 9)
    assert result.per_class["negative"]["precision"] == 0.0

def test_class_absent_from_the_data_has_zero_support():
    result = evaluate_predictions([1, 1], [1, 2])

    assert result.per_class["negative"]["support"] == 0
    assert result.per_class["negative"]["f1"] == 0

def test_per_class_results_follow_label_order():
    result = evaluate_predictions([0, 1, 2], [0, 1, 2])
    
    assert list(result.per_class) == LABELS

def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        evaluate_predictions([0, 1], [0])

def test_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        evaluate_predictions([],[])

def test_rejects_ids_outside_the_label_range():
    with pytest.raises(ValueError, match="class ids"):
        evaluate_predictions([0, 1], [0, 3])
