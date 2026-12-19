"""Thread-safe OpenCV manager for an IP Webcam MJPEG stream."""
from __future__ import annotations

import threading
import time
from typing import Callable
from urllib.parse import urlparse

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when an IP Webcam stream cannot be opened or read."""


class CameraManager:
    """Read the newest BGR frame from an HTTP IP Webcam stream in a worker."""

    def __init__(
        self,
        *,
        capture_factory: Callable[[str], object] = cv2.VideoCapture,
        poll_interval: float = 0.03,
        join_timeout: float = 1.0,
    ) -> None:
        if not callable(capture_factory):
            raise CameraError("capture_factory harus callable.")
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)) or poll_interval <= 0:
            raise CameraError("poll_interval harus angka positif.")
        if isinstance(join_timeout, bool) or not isinstance(join_timeout, (int, float)) or join_timeout <= 0:
            raise CameraError("join_timeout harus angka positif.")
        self._capture_factory = capture_factory
        self._poll_interval = float(poll_interval)
        self._join_timeout = float(join_timeout)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._capture = None
        self._reader: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._connected = False
        self._last_error: str | None = None

    @staticmethod
    def validate_url(stream_url: str) -> str:
        if not isinstance(stream_url, str) or not stream_url.strip():
            raise CameraError("URL kamera wajib diisi.")
        normalized = stream_url.strip()
        try:
            parsed = urlparse(normalized)
            valid = (
                parsed.scheme in {"http", "https"}
                and bool(parsed.hostname)
                and parsed.path.rstrip("/").endswith("/video")
                and parsed.port is not None
            )
        except ValueError as exc:
            raise CameraError(f"URL kamera tidak valid: {exc}") from exc
        if not valid:
            raise CameraError("URL harus berupa HTTP(S) dengan endpoint /video dan port, contoh http://192.168.1.5:8080/video.")
        return normalized

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def connect(self, stream_url: str) -> None:
        """Open stream and start the background reader; opening may block."""
        url = self.validate_url(stream_url)
        with self._lock:
            if self._connected or self._reader is not None and self._reader.is_alive():
                raise CameraError("Kamera sudah terhubung atau sedang dihentikan.")
            self._stop_event.clear()
            self._latest_frame = None
            self._last_error = None
        capture = None
        try:
            capture = self._capture_factory(url)
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                raise CameraError("IP Webcam tidak dapat dibuka. Periksa IP, port, jaringan Wi-Fi, dan status server.")
            with self._lock:
                self._capture = capture
                self._connected = True
                self._reader = threading.Thread(target=self._read_loop, name="ip-webcam-reader", daemon=True)
                self._reader.start()
        except CameraError:
            raise
        except Exception as exc:
            if capture is not None:
                try:
                    capture.release()
                except Exception as release_exc:
                    raise CameraError(f"Gagal membuka kamera: {exc}; gagal melepas resource: {release_exc}") from exc
            raise CameraError(f"Gagal membuka stream IP Webcam: {exc}") from exc

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                capture = self._capture
            if capture is None:
                break
            try:
                success, frame = capture.read()
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Pembacaan kamera gagal: {exc}"
                    self._connected = False
                break
            if not success or not isinstance(frame, np.ndarray) or frame.size == 0:
                with self._lock:
                    self._last_error = "Stream kamera terputus atau tidak mengirim frame valid."
                    self._connected = False
                break
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                with self._lock:
                    self._last_error = "Frame kamera harus berupa citra BGR uint8 tiga kanal."
                    self._connected = False
                break
            with self._lock:
                self._latest_frame = np.ascontiguousarray(frame.copy())
            self._stop_event.wait(self._poll_interval)

    def get_latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def disconnect(self) -> None:
        """Stop the reader and release the OpenCV capture resource."""
        self._stop_event.set()
        with self._lock:
            capture = self._capture
            reader = self._reader
            self._capture = None
            self._connected = False
            self._latest_frame = None
        release_error = None
        if capture is not None:
            try:
                capture.release()
            except Exception as exc:
                release_error = exc
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=self._join_timeout)
        with self._lock:
            if reader is None or not reader.is_alive():
                self._reader = None
        if release_error is not None:
            raise CameraError(f"Gagal melepaskan resource kamera: {release_error}") from release_error
