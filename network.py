"""Model definitions: a small CNN trained from scratch, and DenseNet121 transfer learning."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_VAR = [0.229 ** 2, 0.224 ** 2, 0.225 ** 2]


def _augmentation() -> tf.keras.Sequential:
    # These layers only act during training; at inference they pass the input through unchanged.
    # No horizontal flip: it would move the heart to the wrong side of a chest X-ray.
    return tf.keras.Sequential(
        [
            layers.RandomRotation(0.05, fill_mode="constant"),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
            layers.RandomZoom(0.1, fill_mode="constant"),
        ],
        name="augmentation",
    )


def _preprocess(x):
    x = layers.Rescaling(1.0 / 255)(x)
    return layers.Normalization(mean=IMAGENET_MEAN, variance=IMAGENET_VAR)(x)


def build_model(name: str, img_size, pretrained: bool = True):
    """Return (model, backbone). `backbone` is None for the plain CNN.

    Input: float32 images with values 0-255, shape (H, W, 3). Output: P(COVID) in [0, 1].
    """
    inputs = layers.Input(shape=(*img_size, 3), name="image")
    x = _augmentation()(inputs)
    x = _preprocess(x)

    backbone = None
    if name == "densenet":
        backbone = tf.keras.applications.DenseNet121(
            include_top=False,
            weights="imagenet" if pretrained else None,
            input_shape=(*img_size, 3),
        )
        backbone.trainable = False  # phase 1: train only the new classification head
        x = backbone(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
    elif name == "cnn":
        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D()(x)
        # Global pooling instead of Flatten: ~11M fewer parameters in the dense layer -> less overfitting.
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
    else:
        raise ValueError(f"Unknown model '{name}' (use 'densenet' or 'cnn')")

    # Keep the output layer in float32 so mixed precision stays numerically safe.
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="covid_probability")(x)
    return models.Model(inputs, outputs, name=f"{name}_classifier"), backbone


def unfreeze_top(backbone, n_layers: int = 60) -> None:
    """Phase 2 of transfer learning: unfreeze the last n layers (BatchNorm layers stay frozen)."""
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, learning_rate: float) -> None:
    """(Re)compile. Must be called again after changing which layers are trainable."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
