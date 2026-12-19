"""SVM legacy and ResNet18 transfer-learning configuration defaults."""

SVM_CONFIG = {
    "kernels_to_evaluate": ("rbf", "linear"),
    "c_values": (0.1, 1.0, 10.0),
    "rbf_gamma": "scale",
    "default_kernel": "rbf",
    "random_state": 42,
    "standardize_features": True,
    "class_weight": "balanced",
    "probability": False,
    "selection_metric": "validation_macro_f1",
}

FEATURE_CONFIG = {
    "color_space": "HSV",
    "histogram_bins": (8, 8, 8),
    "hog_orientations": 9,
    "hog_pixels_per_cell": (8, 8),
    "hog_cells_per_block": (2, 2),
    "texture_method": "GLCM",
}

RESNET18_CONFIG = {
    "architecture": "resnet18",
    "num_classes": 7,
    "input_size": 224,
    "epochs": 15,
    "batch_size": 16,
    "backbone_learning_rate": 0.0001,
    "head_learning_rate": 0.001,
    "weight_decay": 0.0001,
    "patience": 5,
    "fine_tuned_layers": ("layer4", "fc"),
    "dominant_class_ids": (2, 3),
    "undersampling_reference": "largest non-dominant training class",
}
