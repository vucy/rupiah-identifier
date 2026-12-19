"""Unit tests for Stage 11 nominal aggregation."""
import pytest

from src.calculation import NominalAggregationError, aggregate_nominals
from src.classification.prediction_validator import ValidatedPrediction


def test_aggregate_nominals_counts_and_excludes_unknown_predictions():
    predictions = [
        ValidatedPrediction(0, 1_000, 2.1, True),
        ValidatedPrediction(0, 1_000, 1.8, True),
        ValidatedPrediction(6, 50_000, 3.2, True),
        ValidatedPrediction(None, None, 0.2, False),
    ]

    result = aggregate_nominals(predictions)

    assert result.total_count == 3
    assert result.total_nominal == 52_000
    assert result.unknown_count == 1
    assert [(item.nominal, item.count, item.subtotal) for item in result.counts if item.count] == [
        (1_000, 2, 2_000), (50_000, 1, 50_000)
    ]
    assert result.to_dict()["currency"] == "IDR"


def test_aggregate_nominals_empty_input_returns_zero_totals():
    result = aggregate_nominals([])

    assert result.total_count == 0
    assert result.total_nominal == 0
    assert result.unknown_count == 0
    assert len(result.counts) == 7


@pytest.mark.parametrize(
    "record",
    [
        ValidatedPrediction(0, 2_000, 1.0, True),
        ValidatedPrediction(99, 1_000, 1.0, True),
        ValidatedPrediction(0, 1_000, 1.0, False),
        {"recognized": True, "class_id": True, "nominal": 1_000},
    ],
)
def test_aggregate_nominals_rejects_invalid_or_inconsistent_prediction(record):
    with pytest.raises(NominalAggregationError):
        aggregate_nominals([record])


def test_aggregate_nominals_rejects_non_iterable_input():
    with pytest.raises(NominalAggregationError):
        aggregate_nominals(None)
