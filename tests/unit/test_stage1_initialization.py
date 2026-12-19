import importlib
import sys

import pytest

from config.class_labels import (
    SUPPORTED_NOMINALS,
    YOLO_CLASS_TO_NOMINAL,
    nominal_from_class_id,
)
from config import model_config, settings


def test_configuration_modules_import_successfully():
    modules = (
        "main",
        "config.settings",
        "config.class_labels",
        "config.model_config",
        "src.input",
        "src.preprocessing",
        "src.detection",
        "src.features",
        "src.classification",
        "src.evaluation",
        "src.calculation",
        "src.visualization",
        "src.gui",
    )
    for module_name in modules:
        assert importlib.import_module(module_name) is not None


def test_seven_nominal_mapping_and_configuration():
    assert len(YOLO_CLASS_TO_NOMINAL) == 7
    assert tuple(sorted(YOLO_CLASS_TO_NOMINAL.values())) == SUPPORTED_NOMINALS
    assert nominal_from_class_id(0) == 1_000
    assert nominal_from_class_id(6) == 50_000
    assert 75_000 not in SUPPORTED_NOMINALS
    assert settings.PROJECT_ROOT.is_dir()
    assert model_config.SVM_CONFIG["probability"] is False


def test_invalid_class_id_is_rejected():
    with pytest.raises(ValueError):
        nominal_from_class_id(7)
    with pytest.raises(TypeError):
        nominal_from_class_id("0")
    with pytest.raises(TypeError):
        nominal_from_class_id(True)
