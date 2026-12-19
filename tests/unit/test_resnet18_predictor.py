"""Unit tests for ResNet18 ROI inference."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from src.classification import resnet18_predictor as predictor_module
from src.classification.resnet18_predictor import (
    ResNet18PredictionError,
    ResNet18Predictor,
)
from src.roi.roi_extractor import ROIResult


class FixedLogitModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.logits.unsqueeze(0).repeat(batch.shape[0], 1)


def make_roi() -> ROIResult:
    image = np.full((48, 96, 3), 120, dtype=np.uint8)
    mask = np.full((48, 96), 255, dtype=np.uint8)
    normalized = np.full((128, 256, 3), 120, dtype=np.uint8)
    normalized_mask = np.full((128, 256), 255, dtype=np.uint8)
    return ROIResult(1, 0, 0, 96, 48, image, mask, normalized, normalized_mask)


def install_fake_checkpoint(monkeypatch: pytest.MonkeyPatch, logits: list[float]) -> None:
    def fake_loader(path, *, device):
        model = FixedLogitModel(logits).to(device).eval()
        return model, {
            "input_size": 224,
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        }

    monkeypatch.setattr(predictor_module, "load_resnet18_checkpoint", fake_loader)


def test_predictor_happy_path_returns_nominal_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_checkpoint(monkeypatch, [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    predictor = ResNet18Predictor("fake.pth", confidence_threshold=0.70, device="cpu")

    predictions = predictor.predict([make_roi()])

    assert len(predictions) == 1
    assert predictions[0].recognized is True
    assert predictions[0].class_id == 0
    assert predictions[0].nominal == 1000
    assert predictions[0].confidence >= 0.70


def test_confidence_equal_to_threshold_is_not_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    logits = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    probability = float(torch.softmax(torch.tensor(logits), dim=0).max().item())
    install_fake_checkpoint(monkeypatch, logits)
    predictor = ResNet18Predictor(
        "fake.pth", confidence_threshold=probability, device="cpu"
    )

    prediction = predictor.predict([make_roi()])[0]

    assert prediction.recognized is True
    assert prediction.confidence == pytest.approx(probability)


def test_invalid_threshold_is_rejected_before_checkpoint_load() -> None:
    with pytest.raises(ResNet18PredictionError, match="rentang 0..1"):
        ResNet18Predictor("does-not-need-to-exist.pth", confidence_threshold=1.5)
