import threading
import time

import numpy as np
import pytest

from src.input.camera_manager import CameraError, CameraManager


class FakeCapture:
    def __init__(self, url, *, opened=True, frame=None):
        self.url = url
        self.opened = opened
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8) if frame is None else frame
        self.released = False
        self.read_count = 0
        self.lock = threading.Lock()

    def isOpened(self):
        return self.opened

    def read(self):
        with self.lock:
            self.read_count += 1
        if self.released:
            return False, None
        return True, self.frame.copy()

    def release(self):
        self.released = True


def test_camera_manager_connects_and_returns_latest_frame():
    capture = FakeCapture("http://192.168.1.5:8080/video")
    manager = CameraManager(capture_factory=lambda url: capture, poll_interval=0.001)
    manager.connect(capture.url)
    deadline = time.monotonic() + 1
    frame = None
    while frame is None and time.monotonic() < deadline:
        frame = manager.get_latest_frame()
        time.sleep(0.005)
    assert manager.is_connected
    assert frame is not None and frame.shape == (48, 64, 3)
    frame[0, 0] = 255
    assert not np.any(manager.get_latest_frame()[0, 0])
    manager.disconnect()
    assert capture.released
    assert not manager.is_connected


def test_camera_manager_accepts_https_video_endpoint():
    assert CameraManager.validate_url(" https://192.168.1.5:8080/video ") == "https://192.168.1.5:8080/video"


def test_camera_manager_rejects_invalid_url_before_opening_capture():
    called = False

    def factory(url):
        nonlocal called
        called = True
        return FakeCapture(url)

    manager = CameraManager(capture_factory=factory)
    with pytest.raises(CameraError, match="endpoint /video"):
        manager.connect("rtsp://192.168.1.5:8080/stream")
    assert not called
