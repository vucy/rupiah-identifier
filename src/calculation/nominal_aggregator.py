"""Integer-safe aggregation of validated Rupiah denomination predictions."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from config.class_labels import SUPPORTED_NOMINALS, YOLO_CLASS_TO_NOMINAL


class NominalAggregationError(ValueError):
    """Raised when prediction records violate the aggregation contract."""


@dataclass(frozen=True, slots=True)
class NominalCount:
    nominal: int
    count: int
    subtotal: int


@dataclass(frozen=True, slots=True)
class AggregationResult:
    counts: tuple[NominalCount, ...]
    total_count: int
    total_nominal: int
    unknown_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": [asdict(item) for item in self.counts],
            "total_count": self.total_count,
            "total_nominal": self.total_nominal,
            "unknown_count": self.unknown_count,
            "currency": "IDR",
        }

    def summary(self) -> str:
        lines = [
            f"{item.nominal}: {item.count} lembar = {item.subtotal}"
            for item in self.counts if item.count
        ]
        lines.extend((
            f"Total lembar dikenali: {self.total_count}",
            f"Total nominal: Rp{self.total_nominal:,}".replace(",", "."),
            f"Objek tidak dikenali: {self.unknown_count}",
        ))
        return "\n".join(lines)


def _read_field(record: Any, field: str) -> Any:
    if isinstance(record, dict):
        if field not in record:
            raise NominalAggregationError(f"Record prediksi tidak memiliki field '{field}'.")
        return record[field]
    if not hasattr(record, field):
        raise NominalAggregationError(f"Record prediksi tidak memiliki atribut '{field}'.")
    return getattr(record, field)


def aggregate_nominals(predictions: Iterable[Any]) -> AggregationResult:
    """Aggregate validated predictions; explicitly rejected unknowns are excluded.

    Accepted records expose ``class_id``, ``nominal`` and ``recognized`` fields,
    matching ``ValidatedPrediction``. Unknown records must have both class_id and
    nominal set to None. Recognized values must match the canonical class mapping.
    """
    if predictions is None or isinstance(predictions, (str, bytes, dict)):
        raise NominalAggregationError("predictions harus berupa iterable record prediksi.")
    try:
        records = iter(predictions)
    except TypeError as exc:
        raise NominalAggregationError("predictions harus iterable.") from exc

    counts: Counter[int] = Counter()
    total_count = 0
    unknown_count = 0
    try:
        for index, record in enumerate(records):
            recognized = _read_field(record, "recognized")
            class_id = _read_field(record, "class_id")
            nominal = _read_field(record, "nominal")
            if not isinstance(recognized, bool):
                raise NominalAggregationError(f"recognized pada record {index} harus boolean.")
            if not recognized:
                if class_id is not None or nominal is not None:
                    raise NominalAggregationError(
                        f"Record unknown {index} harus memiliki class_id dan nominal None."
                    )
                unknown_count += 1
                continue
            if isinstance(class_id, bool) or not isinstance(class_id, int):
                raise NominalAggregationError(f"class_id pada record {index} harus integer.")
            if isinstance(nominal, bool) or not isinstance(nominal, int):
                raise NominalAggregationError(f"nominal pada record {index} harus integer Rupiah.")
            expected_nominal = YOLO_CLASS_TO_NOMINAL.get(class_id)
            if expected_nominal is None or nominal != expected_nominal:
                raise NominalAggregationError(
                    f"Nominal record {index} tidak cocok dengan class_id {class_id}."
                )
            counts[nominal] += 1
            total_count += 1
    except NominalAggregationError:
        raise
    except Exception as exc:
        raise NominalAggregationError(f"Gagal membaca record prediksi: {exc}") from exc

    details = tuple(
        NominalCount(nominal=value, count=counts[value], subtotal=value * counts[value])
        for value in SUPPORTED_NOMINALS
    )
    total_nominal = sum(item.subtotal for item in details)
    if total_nominal < 0 or total_count < 0 or unknown_count < 0:
        raise NominalAggregationError("Hasil agregasi berada di luar batas yang valid.")
    return AggregationResult(details, total_count, total_nominal, unknown_count)
