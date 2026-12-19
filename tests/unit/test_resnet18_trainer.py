"""Tests for the ResNet18 training configuration and model contract."""
import pytest

from src.classification.resnet18_trainer import (
    CNNTrainingError,
    ResNet18TrainingConfig,
    create_resnet18,
)


def test_resnet18_builds_seven_class_model_with_transfer_learning_freeze():
    model = create_resnet18(pretrained=False)

    assert model.fc.out_features == 7
    assert any(parameter.requires_grad for parameter in model.layer4.parameters())
    assert all(not parameter.requires_grad for parameter in model.layer3.parameters())
    assert all(parameter.requires_grad for parameter in model.fc.parameters())


def test_training_config_accepts_smallest_valid_epoch_and_batch():
    config = ResNet18TrainingConfig(epochs=1, batch_size=1, patience=1)

    assert config.epochs == 1
    assert config.batch_size == 1


def test_training_config_rejects_invalid_boundary_values():
    with pytest.raises(CNNTrainingError, match="minimal 1"):
        ResNet18TrainingConfig(epochs=0)

    with pytest.raises(CNNTrainingError, match="finite"):
        ResNet18TrainingConfig(backbone_learning_rate=float("nan"))
