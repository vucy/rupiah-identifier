"""Deterministic preprocessing for Rupiah banknote images.

The color image is retained in BGR for later color-feature extraction. A
separate normalized grayscale image is provided for segmentation stages.
Input arrays are never modified in place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from config.settings import MIN_IMAGE_HEIGHT, MIN_IMAGE_WIDTH


class ImagePreprocessingError(ValueError):
    """Raised when an image cannot be safely preprocessed."""


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Validated preprocessing parameters."""

    max_width: int = 1280
    max_height: int = 960
    denoise_kernel: int = 3
    normalize_intensity: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
            raise ImagePreprocessingError("max_width harus berupa integer.")
        if isinstance(self.max_height, bool) or not isinstance(self.max_height, int):
            raise ImagePreprocessingError("max_height harus berupa integer.")
        if self.max_width < MIN_IMAGE_WIDTH or self.max_height < MIN_IMAGE_HEIGHT:
            raise ImagePreprocessingError(
                f"Batas resize minimal {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT} piksel."
            )
        if isinstance(self.denoise_kernel, bool) or not isinstance(self.denoise_kernel, int):
            raise ImagePreprocessingError("denoise_kernel harus berupa integer.")
        if self.denoise_kernel < 1 or self.denoise_kernel % 2 == 0:
            raise ImagePreprocessingError("denoise_kernel harus berupa integer ganjil positif.")
        if not isinstance(self.normalize_intensity, bool):
            raise ImagePreprocessingError("normalize_intensity harus berupa boolean.")


@dataclass(frozen=True, slots=True)
class PreprocessedImage:
    """Preprocessed image pair and geometry metadata."""

    image_bgr: np.ndarray
    gray: np.ndarray
    original_width: int
    original_height: int
    width: int
    height: int
    scale: float


_DEFAULT_CONFIG: Final[PreprocessingConfig] = PreprocessingConfig()


def _validate_image(image: np.ndarray) -> tuple[np.ndarray, int, int]:
    if not isinstance(image, np.ndarray):
        raise ImagePreprocessingError("Input harus berupa NumPy ndarray.")
    if image.size == 0:
        raise ImagePreprocessingError("Input gambar kosong.")
    if image.dtype != np.uint8:
        raise ImagePreprocessingError("Tipe data gambar harus uint8.")

    if image.ndim == 2:
        height, width = image.shape
        normalized = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        height, width = image.shape[:2]
        normalized = image.copy()
    else:
        raise ImagePreprocessingError(
            "Format gambar tidak didukung; gunakan grayscale 2D atau BGR 3-channel."
        )

    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        raise ImagePreprocessingError(
            f"Resolusi gambar terlalu kecil: minimal {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT} piksel."
        )
    return normalized, width, height


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig = _DEFAULT_CONFIG,
) -> PreprocessedImage:
    """Convert, resize, denoise, and normalize an image for later stages.

    Resizing only downsizes; small inputs are not enlarged. Aspect ratio is
    preserved. The returned BGR image retains color information, while the
    grayscale channel is independently normalized for segmentation.
    """

    if not isinstance(config, PreprocessingConfig):
        raise ImagePreprocessingError("config harus berupa PreprocessingConfig.")

    try:
        bgr, original_width, original_height = _validate_image(image)
        scale = min(
            1.0,
            config.max_width / original_width,
            config.max_height / original_height,
        )
        if scale < 1.0:
            target_width = max(1, int(round(original_width * scale)))
            target_height = max(1, int(round(original_height * scale)))
            bgr = cv2.resize(
                bgr,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )

        if config.denoise_kernel > 1:
            bgr = cv2.medianBlur(bgr, config.denoise_kernel)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if config.normalize_intensity:
            gray = cv2.normalize(
                gray,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
                dtype=cv2.CV_8U,
            )

        height, width = gray.shape
        return PreprocessedImage(
            image_bgr=np.ascontiguousarray(bgr),
            gray=np.ascontiguousarray(gray),
            original_width=original_width,
            original_height=original_height,
            width=width,
            height=height,
            scale=min(width / original_width, height / original_height),
        )
    except ImagePreprocessingError:
        raise
    except (cv2.error, TypeError, ValueError, OverflowError) as exc:
        raise ImagePreprocessingError(f"Gagal melakukan preprocessing gambar: {exc}") from exc
