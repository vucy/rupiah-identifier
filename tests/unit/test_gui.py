"""Unit tests for the Stage 13 GUI state and formatting contracts."""
from pathlib import Path

import numpy as np
import pytest

from src.gui.main_window import (
    GUIError, ImageSession, format_confidence_threshold, format_rupiah,
)


def test_image_session_accepts_valid_image_and_copies_input() -> None:
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    session = ImageSession.create("sample.png", image)

    assert session.path == Path("sample.png")
    assert session.image_bgr.shape == (64, 96, 3)
    assert session.image_bgr.dtype == np.uint8
    assert not np.shares_memory(session.image_bgr, image)


def test_image_session_rejects_minimum_resolution_boundary() -> None:
    image = np.zeros((31, 32, 3), dtype=np.uint8)

    with pytest.raises(GUIError, match="minimal 32x32"):
        ImageSession.create("small.png", image)


def test_image_session_rejects_invalid_image_type() -> None:
    with pytest.raises(GUIError, match="NumPy ndarray"):
        ImageSession.create("invalid.png", [[1, 2], [3, 4]])


def test_format_rupiah_formats_integer_amount() -> None:
    assert format_rupiah(1_250_000) == "Rp1.250.000"


def test_format_rupiah_rejects_boolean_and_negative_amount() -> None:
    with pytest.raises(GUIError):
        format_rupiah(True)
    with pytest.raises(GUIError):
        format_rupiah(-1)



def test_format_confidence_threshold_formats_valid_probability():
    assert format_confidence_threshold(0.7) == "0.70"


def test_format_confidence_threshold_accepts_probability_boundaries():
    assert format_confidence_threshold(0.0) == "0.00"
    assert format_confidence_threshold(1.0) == "1.00"


def test_format_confidence_threshold_rejects_invalid_values():
    with pytest.raises(GUIError):
        format_confidence_threshold(1.01)
    with pytest.raises(GUIError):
        format_confidence_threshold(float("nan"))
    with pytest.raises(GUIError):
        format_confidence_threshold(True)
