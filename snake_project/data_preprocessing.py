"""
data_preprocessing.py
=====================
Handles all dataset preparation:
  - Cleaning corrupt / hidden files
  - Splitting into train / val / test folders (70 / 20 / 10)
  - Building augmented tf.data pipelines ready for training

Usage (run once before training):
    python data_preprocessing.py \
        --src  /content/snake_dataset \
        --dest /content/snake_split
"""

import os
import shutil
import random
import argparse
from PIL import Image

import tensorflow as tf

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42
VALID_EXT  = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")


# ── Step 1: Clean corrupt / hidden files ─────────────────────────────────────
def clean_dataset(src_dir: str) -> int:
    """
    Walk src_dir and remove:
      • hidden files (start with '.')
      • non-image files
      • images PIL cannot open (corrupt)

    Returns the number of files removed.
    """
    removed = 0
    for root, _, files in os.walk(src_dir):
        for fname in files:
            fpath = os.path.join(root, fname)

            # Remove hidden / non-image
            if fname.startswith(".") or not fname.lower().endswith(VALID_EXT):
                os.remove(fpath)
                removed += 1
                continue

            # Remove corrupt images
            try:
                img = Image.open(fpath)
                img.verify()
            except Exception:
                os.remove(fpath)
                removed += 1

    print(f"[clean_dataset] Removed {removed} bad files.")
    return removed


# ── Step 2: Split into train / val / test ────────────────────────────────────
def split_dataset(src_dir: str, dest_dir: str,
                  train_ratio=0.70, val_ratio=0.20, test_ratio=0.10):
    """
    Copies images from src_dir (flat class folders) into:
        dest_dir/
            train/<class>/
            val/<class>/
            test/<class>/

    Ratios must sum to 1.0.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "train + val + test ratios must sum to 1.0"

    random.seed(SEED)
    splits = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    classes = sorted([
        c for c in os.listdir(src_dir)
        if os.path.isdir(os.path.join(src_dir, c))
    ])

    print(f"[split_dataset] Found {len(classes)} classes.")

    for cls in classes:
        cls_src = os.path.join(src_dir, cls)
        images  = [f for f in os.listdir(cls_src) if f.lower().endswith(VALID_EXT)]
        random.shuffle(images)

        n       = len(images)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        buckets = {
            "train": images[:n_train],
            "val":   images[n_train: n_train + n_val],
            "test":  images[n_train + n_val:]
        }

        for split_name, split_files in buckets.items():
            dest = os.path.join(dest_dir, split_name, cls)
            os.makedirs(dest, exist_ok=True)
            for fname in split_files:
                shutil.copy(os.path.join(cls_src, fname), os.path.join(dest, fname))

    # Print summary
    for split_name in splits:
        total = sum(
            len(os.listdir(os.path.join(dest_dir, split_name, c)))
            for c in classes
            if os.path.isdir(os.path.join(dest_dir, split_name, c))
        )
        print(f"  {split_name:>6}: {total} images")

    print("[split_dataset] Done.")


# ── Step 3: Build tf.data pipelines ──────────────────────────────────────────
def _augmentation_layer():
    """Returns a Keras Sequential augmentation block."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomTranslation(0.10, 0.10),
        tf.keras.layers.RandomBrightness(0.10),
    ], name="augmentation")


def build_datasets(split_dir: str):
    """
    Builds train / val / test tf.data.Dataset objects from split_dir.

    NOTE: Images are NOT divided by 255 here.
          EfficientNetB3 includes its own preprocessing internally;
          passing already-normalized [0,1] values would hurt accuracy.

    Returns:
        train_ds, val_ds, test_ds, class_names (list[str])
    """
    AUTOTUNE = tf.data.AUTOTUNE

    def _load(directory, shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            directory,
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=shuffle
        )

    train_ds = _load(os.path.join(split_dir, "train"), shuffle=True)
    val_ds   = _load(os.path.join(split_dir, "val"),   shuffle=False)
    test_ds  = _load(os.path.join(split_dir, "test"),  shuffle=False)

    class_names = train_ds.class_names

    # Performance: cache → (augment on train only) → prefetch
    augment = _augmentation_layer()

    train_ds = (train_ds
                .map(lambda x, y: (augment(x, training=True), y),
                     num_parallel_calls=AUTOTUNE)
                .cache()
                .prefetch(AUTOTUNE))

    val_ds  = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    print(f"[build_datasets] Classes : {len(class_names)}")
    print(f"[build_datasets] Sample  : {class_names[:5]} ...")
    return train_ds, val_ds, test_ds, class_names


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src",  required=True, help="Source dataset folder (flat class dirs)")
    parser.add_argument("--dest", required=True, help="Destination split folder")
    args = parser.parse_args()

    print("=== Step 1: Cleaning dataset ===")
    clean_dataset(args.src)

    print("\n=== Step 2: Splitting dataset ===")
    split_dataset(args.src, args.dest)

    print("\n=== Step 3: Verifying pipelines ===")
    train_ds, val_ds, test_ds, class_names = build_datasets(args.dest)
    print("Pipelines ready.")
