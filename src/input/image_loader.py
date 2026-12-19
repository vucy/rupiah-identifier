"""Local image loading with explicit validation and Unicode-path support."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config.settings import SUPPORTED_IMAGE_EXTENSIONS


class ImageLoadError(ValueError):
    """Raised when an image path cannot be loaded as a supported image."""


def load_image(image_path: str | Path) -> np.ndarray:
    """Load a local image as a BGR uint8 array without modifying the source file."""

    if not isinstance(image_path, (str, Path)):
        raise ImageLoadError("image_path harus berupa string atau pathlib.Path.")

    try:
        path = Path(image_path).expanduser()
        if not path.suffix or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
            raise ImageLoadError(f"Format file tidak didukung. Ekstensi yang didukung: {allowed}.")
        if not path.exists():
            raise ImageLoadError(f"File gambar tidak ditemukan: {path}")
        if not path.is_file():
            raise ImageLoadError(f"Path bukan file: {path}")

        encoded = np.fromfile(path, dtype=np.uint8)
        if encoded.size == 0:
            raise ImageLoadError(f"File gambar kosong: {path}")
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ImageLoadError(f"File tidak dapat didekode sebagai gambar: {path}")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ImageLoadError(f"Hasil decode memiliki format gambar tidak valid: {path}")
        return np.ascontiguousarray(image)
    except ImageLoadError:
        raise
    except (OSError, cv2.error, TypeError, ValueError) as exc:
        raise ImageLoadError(f"Gagal membaca file gambar '{image_path}': {exc}") from exc
