"""
train_model.py
==============
Defines, trains, and saves the snake classification model.

Architecture:
  • Base  : EfficientNetB3 pretrained on ImageNet (frozen in Phase 1)
  • Head  : GlobalAvgPool → BatchNorm → Dense(256) → Dropout → Dense(128)
            → Dropout → Softmax output

Two-phase training:
  Phase 1 — Only the new head is trained (base frozen).
  Phase 2 — Last 40 layers of EfficientNet unfrozen and fine-tuned
             at a much smaller learning rate.

Usage (Colab / terminal):
    python train_model.py \
        --data  /content/snake_split \
        --out   /content/snake_model_final.keras \
        --epochs_head 15 \
        --epochs_fine 15
"""

import os
import argparse
import json

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

from data_preprocessing import build_datasets


# ── Hyperparameters ───────────────────────────────────────────────────────────
IMG_SIZE        = (224, 224)
BATCH_SIZE      = 32
LR_HEAD         = 1e-3   # Phase 1: train head only
LR_FINETUNE     = 1e-5   # Phase 2: fine-tune top EfficientNet layers
UNFREEZE_LAYERS = 40     # How many layers from the top to unfreeze in Phase 2
DROPOUT_1       = 0.40
DROPOUT_2       = 0.30


# ── Model builder ─────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> Model:
    """
    Builds the full classification model.

    - EfficientNetB3 base (include_top=False, imagenet weights)
    - Custom classification head with BatchNorm + Dropout for regularisation
    - Augmentation is handled in the data pipeline (data_preprocessing.py),
      NOT inside the model, so inference doesn't accidentally augment images.

    Args:
        num_classes: Number of snake species to classify.

    Returns:
        Compiled Keras Model (Phase 1 — base frozen).
    """
    base_model = EfficientNetB3(
        include_top=False,
        input_shape=(224, 224, 3),
        weights="imagenet"
    )
    base_model.trainable = False   # Freeze all base layers for Phase 1

    inputs = tf.keras.Input(shape=(224, 224, 3), name="image_input")

    # Pass training=False so BN layers inside EfficientNet stay in
    # inference mode even when the model is called with training=True.
    x = base_model(inputs, training=False)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(DROPOUT_1, name="drop_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(DROPOUT_2, name="drop_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs, name="snake_classifier")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_HEAD),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ── Callbacks helper ──────────────────────────────────────────────────────────
def _make_callbacks(checkpoint_path: str):
    return [
        EarlyStopping(
            monitor="val_accuracy", patience=5,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
        ModelCheckpoint(
            checkpoint_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
    ]


# ── Training orchestrator ─────────────────────────────────────────────────────
def train(data_dir: str, output_path: str,
          epochs_head: int = 15, epochs_fine: int = 15):
    """
    Full two-phase training pipeline.

    Args:
        data_dir    : Root folder with train/ val/ test/ subdirectories.
        output_path : Where to save the final .keras model file.
        epochs_head : Max epochs for Phase 1 (head only).
        epochs_fine : Max epochs for Phase 2 (fine-tuning).
    """
    # ── Load data ──
    train_ds, val_ds, test_ds, class_names = build_datasets(data_dir)
    num_classes = len(class_names)

    # Save class names alongside the model for use in the app
    names_path = output_path.replace(".keras", "_classes.json")
    with open(names_path, "w") as f:
        json.dump(class_names, f)
    print(f"Class names saved → {names_path}")

    # ── Build model ──
    model = build_model(num_classes)
    model.summary()

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 1 — Train only the custom head
    # EfficientNet is fully frozen; only Dense layers learn.
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 1 — Training classification head (base frozen)")
    print("="*60)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_head,
        callbacks=_make_callbacks("checkpoint_phase1.keras")
    )

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 2 — Fine-tune top layers of EfficientNet
    # Unfreeze the last UNFREEZE_LAYERS layers and train at tiny LR.
    # This gently adapts the high-level features to snake images without
    # destroying the ImageNet weights learned in the lower layers.
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"PHASE 2 — Fine-tuning top {UNFREEZE_LAYERS} EfficientNet layers")
    print("="*60)

    # Get the EfficientNet base (first layer of our model after Input)
    base_model = model.get_layer("efficientnetb3")
    base_model.trainable = True

    for layer in base_model.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False

    # Recompile with much smaller learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_FINETUNE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_fine,
        callbacks=_make_callbacks("checkpoint_phase2.keras")
    )

    # ── Save final model ──
    model.save(output_path)
    print(f"\nModel saved → {output_path}")

    # ── Save combined training history ──
    history_path = output_path.replace(".keras", "_history.json")
    combined = {}
    for key in history1.history:
        combined[key] = history1.history[key] + history2.history.get(key, [])
    with open(history_path, "w") as f:
        json.dump(combined, f)
    print(f"History  saved → {history_path}")

    return model, history1, history2, class_names


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",         required=True)
    parser.add_argument("--out",          default="snake_model_final.keras")
    parser.add_argument("--epochs_head",  type=int, default=15)
    parser.add_argument("--epochs_fine",  type=int, default=15)
    args = parser.parse_args()

    train(args.data, args.out, args.epochs_head, args.epochs_fine)
