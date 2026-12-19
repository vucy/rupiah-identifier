"""Regression tests for consistent GUI result state after failed operations."""
from types import SimpleNamespace

import pytest

from src.gui import main_window
from src.gui.main_window import RupiahIdentifierApp


class FakeVariable:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class FakeTree:
    def __init__(self):
        self.rows = {}

    def item(self, item_id, *, values):
        self.rows[item_id] = values


class FakeWidget:
    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class FakeFrame:
    def __init__(self, children=()):
        self.children = list(children)

    def winfo_children(self):
        return list(self.children)


class FakeButton:
    def configure(self, **kwargs):
        self.state = kwargs.get("state")


class FakeLabel:
    def configure(self, **kwargs):
        self.options = kwargs


class FakeRoot:
    pass


def _reset_app(children=()):
    app = object.__new__(RupiahIdentifierApp)
    app.summary_tree = FakeTree()
    app.recognized_var = FakeVariable()
    app.unknown_var = FakeVariable()
    app.total_var = FakeVariable()
    app.output_frame = FakeFrame(children)
    app._result_photos = [object()]
    return app


def test_reset_summary_clears_all_nominal_rows_and_result_artifacts():
    child = FakeWidget()
    app = _reset_app([child])

    RupiahIdentifierApp._reset_summary(app)

    assert len(app.summary_tree.rows) == 7
    assert app.summary_tree.rows["1000"] == ("Rp1.000", "0", "Rp0")
    assert app.summary_tree.rows["100000"] == ("Rp100.000", "0", "Rp0")
    assert app.recognized_var.value == "Lembar dikenali: -"
    assert app.unknown_var.value == "Objek unknown: -"
    assert app.total_var.value == "TOTAL: -"
    assert child.destroyed is True
    assert app._result_photos == []


def test_reset_summary_handles_empty_result_panel():
    app = _reset_app()
    app._result_photos.clear()

    RupiahIdentifierApp._reset_summary(app)

    assert len(app.summary_tree.rows) == 7
    assert app.output_frame.winfo_children() == []


def test_choose_image_failure_invalidates_previous_result_and_resets_summary(monkeypatch):
    app = object.__new__(RupiahIdentifierApp)
    app.root = FakeRoot()
    app.session = object()
    app.last_result = object()
    app.image_loader = lambda _path: (_ for _ in ()).throw(ValueError("corrupt image"))
    app.process_button = FakeButton()
    app.preview_label = FakeLabel()
    app.file_var = FakeVariable()
    app.status_var = FakeVariable()
    app.reset_called = False

    def reset_summary():
        app.reset_called = True

    app._reset_summary = reset_summary
    monkeypatch.setattr(main_window.filedialog, "askopenfilename", lambda **_kwargs: "bad.png")
    monkeypatch.setattr(main_window.messagebox, "showerror", lambda *_args, **_kwargs: None)

    app.choose_image()

    assert app.session is None
    assert app.last_result is None
    assert app.process_button.state == main_window.tk.DISABLED
    assert app.reset_called is True
    assert app.file_var.value == "File: -"
    assert app.status_var.value == "Gagal memuat gambar."
