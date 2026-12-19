import numpy as np
import pytest

from src.gui.main_window import GUIError, ImageSession, RupiahIdentifierApp
from src.input.camera_manager import CameraError


class FakeVar:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class FakeWidget:
    def __init__(self):
        self.state = None

    def configure(self, **kwargs):
        self.state = kwargs.get("state", self.state)


class FakeCameraManager:
    def __init__(self, frame=None):
        self.frame = frame
        self.disconnected = False
        self.is_connected = True

    def get_latest_frame(self):
        if self.frame is None:
            return None
        return self.frame.copy()

    def disconnect(self):
        self.disconnected = True
        self.is_connected = False


@pytest.fixture
def app_stub():
    app = RupiahIdentifierApp.__new__(RupiahIdentifierApp)
    app.root = object()
    app.camera_manager = FakeCameraManager(np.zeros((48, 64, 3), dtype=np.uint8))
    app.session = None
    app._camera_preview_paused = False
    app.file_var = FakeVar()
    app.status_var = FakeVar()
    app.integration_var = FakeVar()
    app.process_button = FakeWidget()
    app.camera_connect_button = FakeWidget()
    app.camera_url_entry = FakeWidget()
    app.camera_disconnect_button = FakeWidget()
    app.snapshot_button = FakeWidget()
    app._show_preview = lambda image: None
    app._reset_summary = lambda: None
    return app


def test_capture_snapshot_creates_valid_session_and_enables_inference(app_stub):
    app_stub.capture_snapshot()
    assert isinstance(app_stub.session, ImageSession)
    assert app_stub.session.image_bgr.shape == (48, 64, 3)
    assert app_stub._camera_preview_paused is True
    assert app_stub.process_button.state == "normal"
    assert app_stub.file_var.value == "Sumber: IP Webcam (snapshot)"


def test_capture_snapshot_rejects_missing_frame(app_stub, monkeypatch):
    app_stub.camera_manager.frame = None
    errors = []
    monkeypatch.setattr("src.gui.main_window.messagebox.showerror", lambda *a, **k: errors.append(a))
    app_stub.capture_snapshot()
    assert app_stub.session is None
    assert errors


def test_disconnect_releases_camera_and_disables_camera_controls(app_stub):
    app_stub.disconnect_camera()
    assert app_stub.camera_manager.disconnected is True
    assert app_stub.camera_connect_button.state == "normal"
    assert app_stub.camera_disconnect_button.state == "disabled"
    assert app_stub.snapshot_button.state == "disabled"
    assert app_stub.status_var.value == "Kamera terputus."
