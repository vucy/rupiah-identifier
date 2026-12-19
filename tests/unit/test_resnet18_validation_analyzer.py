import numpy as np
import pytest

from scripts.analyze_resnet18_validation import evaluate_predictions


def test_evaluate_predictions_happy_path():
    y_true = np.array([0, 1, 2, 3, 4, 5, 6])
    logits = np.full((7, 7), -5.0)

    for class_id in range(7):
        logits[class_id, class_id] = 5.0

    result = evaluate_predictions(
        y_true=y_true,
        logits=logits,
        confidence_threshold=0.70,
    )

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["y_pred"].tolist() == y_true.tolist()
    assert result["would_be_unknown"].sum() == 0
    assert result["confusion_matrix"].shape == (7, 7)


def test_evaluate_predictions_threshold_boundary_zero():
    y_true = np.array([0, 1])
    logits = np.array(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    result = evaluate_predictions(
        y_true=y_true,
        logits=logits,
        confidence_threshold=0.0,
    )

    assert result["would_be_unknown"].tolist() == [False, False]
    assert result["accuracy"] == 1.0


def test_evaluate_predictions_rejects_invalid_logit_shape():
    y_true = np.array([0, 1, 2])
    logits = np.zeros((2, 7), dtype=np.float64)

    with pytest.raises(ValueError, match="Jumlah baris logits"):
        evaluate_predictions(
            y_true=y_true,
            logits=logits,
        )