"""Single source of truth for YOLO class IDs and Rupiah denominations."""

from types import MappingProxyType

YOLO_CLASS_TO_NOMINAL = MappingProxyType({
    0: 1_000,
    1: 10_000,
    2: 100_000,
    3: 2_000,
    4: 20_000,
    5: 5_000,
    6: 50_000,
})

SUPPORTED_NOMINALS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)


def nominal_from_class_id(class_id: int) -> int:
    """Return the denomination for a YOLO class ID."""
    if isinstance(class_id, bool) or not isinstance(class_id, int):
        raise TypeError("class_id harus berupa integer.")
    try:
        return YOLO_CLASS_TO_NOMINAL[class_id]
    except KeyError as exc:
        raise ValueError(f"class_id tidak dikenal: {class_id}") from exc
