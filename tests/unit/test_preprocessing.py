"""Unit tests for Stage 4 image preprocessing."""

import numpy as np
import pytest

from src.preprocessing.image_preprocessor import (
    ImagePreprocessingError,
    PreprocessingConfig,
    preprocess_image,
)


def test_preprocess_valid_bgr_image_preserves_color_and_is_deterministic():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:, :160] = (20, 80, 180)
    image[:, 160:] = (180, 80, 20)
    original = image.copy()

    first = preprocess_image(image)
    second = preprocess_image(image)

    assert first.image_bgr.shape == (240, 320, 3)
    assert first.gray.shape == (240, 320)
    assert first.image_bgr.dtype == np.uint8
    assert first.gray.dtype == np.uint8
    assert np.array_equal(first.image_bgr, second.image_bgr)
    assert np.array_equal(first.gray, second.gray)
    assert np.array_equal(image, original)
    assert first.original_width == first.width == 320
    assert first.original_height == first.height == 240


def test_resize_boundary_preserves_aspect_ratio_and_does_not_upscale():
    image = np.full((960, 1920, 3), 127, dtype=np.uint8)
    result = preprocess_image(image, PreprocessingConfig(max_width=640, max_height=480))

    assert result.width == 640
    assert result.height == 320
    assert result.scale == pytest.approx(1 / 3)

    small = np.full((32, 32), 90, dtype=np.uint8)
    small_result = preprocess_image(small)
    assert small_result.image_bgr.shape == (32, 32, 3)
    assert small_result.gray.shape == (32, 32)


@pytest.mark.parametrize(
    "image",
    [
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((20, 40, 3), dtype=np.uint8),
        np.zeros((40, 40, 4), dtype=np.uint8),
        np.zeros((40, 40, 3), dtype=np.float32),
        None,
    ],
)
def test_invalid_or_unsupported_image_is_rejected(image):
    with pytest.raises(ImagePreprocessingError):
        preprocess_image(image)


def test_invalid_preprocessing_configuration_is_rejected():
    with pytest.raises(ImagePreprocessingError):
        PreprocessingConfig(denoise_kernel=2)


def test_load_image_reads_supported_file(tmp_path):
    import cv2

    from src.input.image_loader import load_image

    image = np.full((48, 64, 3), (15, 80, 170), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    image_path = tmp_path / "citra_uji.png"
    encoded.tofile(image_path)

    loaded = load_image(image_path)
    assert loaded.shape == (48, 64, 3)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, image)


def test_load_image_rejects_missing_unsupported_and_corrupt_files(tmp_path):
    from src.input.image_loader import ImageLoadError, load_image

    with pytest.raises(ImageLoadError, match="tidak ditemukan"):
        load_image(tmp_path / "missing.png")

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImageLoadError, match="tidak didukung"):
        load_image(unsupported)

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-jpeg")
    with pytest.raises(ImageLoadError, match="tidak dapat didekode"):
        load_image(corrupt)
