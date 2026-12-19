"""ResNet18 transfer-learning trainer for seven Rupiah banknote classes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from config.class_labels import YOLO_CLASS_TO_NOMINAL


class CNNTrainingError(ValueError):
    """Raised for invalid CNN training input, execution, or artifact errors."""


@dataclass(frozen=True, slots=True)
class ResNet18TrainingConfig:
    epochs: int = 15
    batch_size: int = 16
    backbone_learning_rate: float = 0.0001
    head_learning_rate: float = 0.001
    weight_decay: float = 0.0001
    patience: int = 5
    num_workers: int = 0
    seed: int = 42
    input_size: int = 224

    def __post_init__(self) -> None:
        integer_fields = {
            "epochs": self.epochs, "batch_size": self.batch_size,
            "patience": self.patience, "num_workers": self.num_workers,
            "seed": self.seed, "input_size": self.input_size,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise CNNTrainingError(f"{name} harus berupa integer.")
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise CNNTrainingError("epochs, batch_size, dan patience harus minimal 1.")
        if self.num_workers < 0 or self.seed < 0 or self.input_size < 32:
            raise CNNTrainingError("num_workers/seed tidak boleh negatif dan input_size minimal 32.")
        for name, value in (
            ("backbone_learning_rate", self.backbone_learning_rate),
            ("head_learning_rate", self.head_learning_rate),
            ("weight_decay", self.weight_decay),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise CNNTrainingError(f"{name} harus berupa angka finite.")
            if value <= 0:
                raise CNNTrainingError(f"{name} harus lebih besar dari nol.")


DEFAULT_RESNET18_CONFIG = ResNet18TrainingConfig()


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    validation_loss: float
    validation_accuracy: float
    validation_macro_f1: float
    validation_balanced_accuracy: float


@dataclass(frozen=True, slots=True)
class ResNet18TrainingResult:
    checkpoint_path: Path
    best_epoch: int
    epochs_completed: int
    best_validation_accuracy: float
    best_validation_macro_f1: float
    best_validation_balanced_accuracy: float
    history: tuple[EpochMetrics, ...]


def create_resnet18(*, pretrained: bool = True, num_classes: int = 7) -> nn.Module:
    """Create ResNet18 with layer1-3 frozen and layer4 + classifier trainable."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes != 7:
        raise CNNTrainingError("Model harus memiliki tepat tujuh output class.")
    try:
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
    except Exception as exc:
        raise CNNTrainingError(
            "Gagal memuat ResNet18/pretrained weights. Periksa koneksi internet atau cache "
            f"torchvision. Detail: {exc}"
        ) from exc
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _validate_loader(name: str, loader: Any) -> None:
    if not isinstance(loader, DataLoader):
        raise CNNTrainingError(f"{name} harus berupa torch.utils.data.DataLoader.")
    if len(loader) == 0:
        raise CNNTrainingError(f"{name} tidak boleh kosong.")


def _atomic_save(payload: dict[str, Any], destination: Path) -> Path:
    destination = destination.expanduser().resolve()
    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.stem}_", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        torch.save(payload, temporary_path)
        os.replace(temporary_path, destination)
        return destination
    except Exception as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                raise CNNTrainingError(
                    f"Gagal menyimpan checkpoint: {exc}; cleanup juga gagal: {cleanup_exc}"
                ) from exc
        if isinstance(exc, CNNTrainingError):
            raise
        raise CNNTrainingError(f"Gagal menyimpan checkpoint '{destination}': {exc}") from exc


def train_resnet18(
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: ResNet18TrainingConfig = DEFAULT_RESNET18_CONFIG,
    checkpoint_path: str | Path,
    pretrained: bool = True,
    device: str | torch.device | None = None,
) -> ResNet18TrainingResult:
    """Fine-tune ResNet18; model selection uses validation macro-F1 only."""
    if not isinstance(config, ResNet18TrainingConfig):
        raise CNNTrainingError("config harus berupa ResNet18TrainingConfig.")
    _validate_loader("train_loader", train_loader)
    _validate_loader("validation_loader", validation_loader)
    if not isinstance(pretrained, bool):
        raise CNNTrainingError("pretrained harus boolean.")
    try:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        selected_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise CNNTrainingError("CUDA diminta tetapi tidak tersedia.")
        model = create_resnet18(pretrained=pretrained)
        model.to(selected_device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            (
                {"params": model.layer4.parameters(), "lr": config.backbone_learning_rate},
                {"params": model.fc.parameters(), "lr": config.head_learning_rate},
            ),
            weight_decay=config.weight_decay,
        )
        use_amp = selected_device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except CNNTrainingError:
        raise
    except Exception as exc:
        raise CNNTrainingError(f"Inisialisasi training ResNet18 gagal: {exc}") from exc

    destination = Path(checkpoint_path)
    history: list[EpochMetrics] = []
    best_macro_f1 = -1.0
    best_accuracy = 0.0
    best_balanced = 0.0
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        try:
            for images, labels in train_loader:
                images = images.to(selected_device, non_blocking=True)
                labels = labels.to(selected_device, dtype=torch.long, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=selected_device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                batch_size = int(labels.shape[0])
                train_loss_sum += float(loss.detach().item()) * batch_size
                train_samples += batch_size
            if train_samples == 0:
                raise CNNTrainingError("Training loader tidak menghasilkan sampel.")

            model.eval()
            valid_loss_sum = 0.0
            valid_samples = 0
            all_labels: list[int] = []
            all_predictions: list[int] = []
            with torch.no_grad():
                for images, labels in validation_loader:
                    images = images.to(selected_device, non_blocking=True)
                    labels = labels.to(selected_device, dtype=torch.long, non_blocking=True)
                    with torch.amp.autocast(device_type=selected_device.type, enabled=use_amp):
                        logits = model(images)
                        loss = criterion(logits, labels)
                    predictions = torch.argmax(logits, dim=1)
                    batch_size = int(labels.shape[0])
                    valid_loss_sum += float(loss.item()) * batch_size
                    valid_samples += batch_size
                    all_labels.extend(labels.cpu().tolist())
                    all_predictions.extend(predictions.cpu().tolist())
            if valid_samples == 0:
                raise CNNTrainingError("Validation loader tidak menghasilkan sampel.")

            accuracy = float(accuracy_score(all_labels, all_predictions))
            macro_f1 = float(f1_score(
                all_labels, all_predictions, labels=sorted(YOLO_CLASS_TO_NOMINAL),
                average="macro", zero_division=0,
            ))
            balanced = float(balanced_accuracy_score(all_labels, all_predictions))
            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss_sum / train_samples,
                validation_loss=valid_loss_sum / valid_samples,
                validation_accuracy=accuracy,
                validation_macro_f1=macro_f1,
                validation_balanced_accuracy=balanced,
            )
            history.append(metrics)

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_accuracy = accuracy
                best_balanced = balanced
                best_epoch = epoch
                stale_epochs = 0
                payload = {
                    "artifact_version": 1,
                    "architecture": "resnet18",
                    "num_classes": 7,
                    "class_to_nominal": {str(k): int(v) for k, v in YOLO_CLASS_TO_NOMINAL.items()},
                    "input_size": config.input_size,
                    "normalization": {
                        "mean": [0.485, 0.456, 0.406],
                        "std": [0.229, 0.224, 0.225],
                    },
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "training_config": asdict(config),
                    "validation_metrics": asdict(metrics),
                    "torch_version": str(torch.__version__),
                    "scikit_learn_version": sklearn.__version__,
                    "pretrained": pretrained,
                    "fine_tuned_layers": ["layer4", "fc"],
                }
                _atomic_save(payload, destination)
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break
        except CNNTrainingError:
            raise
        except Exception as exc:
            raise CNNTrainingError(f"Training epoch {epoch} gagal: {exc}") from exc

    if best_epoch == 0 or not destination.is_file():
        raise CNNTrainingError("Training tidak menghasilkan checkpoint model yang valid.")
    return ResNet18TrainingResult(
        checkpoint_path=destination.expanduser().resolve(),
        best_epoch=best_epoch,
        epochs_completed=len(history),
        best_validation_accuracy=best_accuracy,
        best_validation_macro_f1=best_macro_f1,
        best_validation_balanced_accuracy=best_balanced,
        history=tuple(history),
    )


def load_resnet18_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load and validate a saved ResNet18 checkpoint."""
    source = Path(checkpoint_path).expanduser().resolve()
    if not source.is_file():
        raise CNNTrainingError(f"Checkpoint tidak ditemukan: {source}")
    try:
        payload = torch.load(source, map_location=device, weights_only=True)
    except Exception as exc:
        raise CNNTrainingError(f"Gagal membaca checkpoint '{source}': {exc}") from exc
    if not isinstance(payload, dict) or payload.get("architecture") != "resnet18":
        raise CNNTrainingError("Format checkpoint tidak valid atau arsitektur bukan ResNet18.")
    if payload.get("num_classes") != 7 or payload.get("class_to_nominal") != {
        str(k): int(v) for k, v in YOLO_CLASS_TO_NOMINAL.items()
    }:
        raise CNNTrainingError("Checkpoint tidak sesuai dengan tujuh kelas nominal Rupiah.")
    try:
        model = create_resnet18(pretrained=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(torch.device(device))
        model.eval()
    except Exception as exc:
        raise CNNTrainingError(f"State dictionary checkpoint tidak valid: {exc}") from exc
    return model, payload
