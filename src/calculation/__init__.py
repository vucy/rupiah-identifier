"""Nominal aggregation modules."""

from .nominal_aggregator import (
    AggregationResult,
    NominalAggregationError,
    NominalCount,
    aggregate_nominals,
)

__all__ = [
    "AggregationResult",
    "NominalAggregationError",
    "NominalCount",
    "aggregate_nominals",
]
