"""
evaluate_model.py
=================
Loads a saved model and generates:
  • Overall accuracy on the test set
  • Per-class Precision / Recall / F1-Score (classification report)
  • Confusion matrix (saved as PNG)
  • Training history plot (saved as PNG)

Usage:
    python evaluate_model.py \
        --model  snake_model_final.keras \
        --data   /content/snake_split \
        --outdir ./eval_results
"""

import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (works on servers)
import matplotlib.pyplot as plt

import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

from data_preprocessing import build_datasets


# ── Prediction helper ─────────────────────────────────────────────────────────
def get_predictions(model, dataset):
    """
    Runs model over the entire dataset and returns (y_true, y_pred) arrays.
    """
    y_true, y_pred = [], []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    return np.array(y_true), np.array(y_pred)


# ── Accuracy + classification report ─────────────────────────────────────────
def print_and_save_report(y_true, y_pred, class_names, outdir):
    """
    Prints overall accuracy and per-class metrics, and saves them to a .txt.
    """
    accuracy = accuracy_score(y_true, y_pred)

    # Only report labels that actually appear in the test set
    unique_labels  = np.unique(y_true)
    target_names   = [class_names[i] for i in unique_labels]

    report = classification_report(
        y_true, y_pred,
        labels=unique_labels,
        target_names=target_names,
        digits=4,
        zero_division=0
    )

    print("=" * 60)
    print(f"TEST ACCURACY : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print("=" * 60)
    print("\nCLASSIFICATION REPORT:\n")
    print(report)

    out_path = os.path.join(outdir, "classification_report.txt")
    with open(out_path, "w") as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n{report}")
    print(f"Report saved → {out_path}")

    return accuracy, unique_labels, target_names


# ── Confusion matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, unique_labels, target_names, outdir):
    """
    Plots and saves a confusion matrix as confusion_matrix.png.
    Automatically scales figure size with number of classes.
    """
    cm   = confusion_matrix(y_true, y_pred, labels=unique_labels)
    size = max(10, len(unique_labels) // 2)

    fig, ax = plt.subplots(figsize=(size, size))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(xticks_rotation=90, cmap="Blues", values_format="d", ax=ax,
              colorbar=False)
    ax.set_title("Snake Species — Confusion Matrix", fontsize=14, pad=15)
    plt.tight_layout()

    out_path = os.path.join(outdir, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved → {out_path}")


# ── Training history plot ─────────────────────────────────────────────────────
def plot_training_history(history_path: str, outdir: str):
    """
    Reads the combined history JSON saved by train_model.py and
    plots accuracy + loss curves with a marker at the fine-tune boundary.
    """
    if not os.path.exists(history_path):
        print(f"[plot_training_history] No history file at {history_path} — skipping.")
        return

    with open(history_path) as f:
        history = json.load(f)

    acc      = history.get("accuracy", [])
    val_acc  = history.get("val_accuracy", [])
    loss     = history.get("loss", [])
    val_loss = history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs_range, acc,     label="Train Accuracy",  color="#2196F3")
    ax1.plot(epochs_range, val_acc, label="Val Accuracy",    color="#FF9800", linestyle="--")
    ax1.set_title("Accuracy per Epoch")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs_range, loss,     label="Train Loss",  color="#2196F3")
    ax2.plot(epochs_range, val_loss, label="Val Loss",    color="#FF9800", linestyle="--")
    ax2.set_title("Loss per Epoch")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=15)
    plt.tight_layout()

    out_path = os.path.join(outdir, "training_history.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"History plot  saved → {out_path}")


# ── Top-N misclassified examples ──────────────────────────────────────────────
def plot_top_errors(model, test_ds, class_names, outdir, n=10):
    """
    Finds the N most-confident wrong predictions and saves a sample grid.
    Helpful for understanding what the model still struggles with.
    """
    wrong_images, wrong_true, wrong_pred, wrong_conf = [], [], [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        pred_classes = np.argmax(preds, axis=1)
        confidences  = np.max(preds, axis=1)

        for i in range(len(labels)):
            if pred_classes[i] != labels[i].numpy():
                wrong_images.append(images[i].numpy().astype("uint8"))
                wrong_true.append(labels[i].numpy())
                wrong_pred.append(pred_classes[i])
                wrong_conf.append(confidences[i])

    if not wrong_images:
        print("[plot_top_errors] No misclassifications found!")
        return

    # Sort by confidence descending (worst confident mistakes first)
    order = np.argsort(wrong_conf)[::-1][:n]

    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).flatten()

    for idx, ax in zip(order, axes):
        img = wrong_images[idx]
        # EfficientNet receives raw 0-255; rescale for display only
        ax.imshow(img)
        true_name = class_names[wrong_true[idx]]
        pred_name = class_names[wrong_pred[idx]]
        ax.set_title(
            f"True: {true_name}\nPred: {pred_name}\n({wrong_conf[idx]*100:.1f}%)",
            fontsize=7, color="red"
        )
        ax.axis("off")

    for ax in axes[len(order):]:
        ax.axis("off")

    plt.suptitle("Top Misclassified Examples", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(outdir, "top_errors.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Error grid    saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def evaluate(model_path: str, data_dir: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)

    # Load model
    print(f"Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)

    # Load class names
    names_path = model_path.replace(".keras", "_classes.json")
    if os.path.exists(names_path):
        with open(names_path) as f:
            class_names = json.load(f)
    else:
        # Fall back to reading from the split directory
        _, _, _, class_names = build_datasets(data_dir)

    # Build datasets (we only need test here, but build_datasets returns all)
    _, _, test_ds, _ = build_datasets(data_dir)

    # Predictions
    print("Running predictions on test set ...")
    y_true, y_pred = get_predictions(model, test_ds)

    # Report
    accuracy, unique_labels, target_names = print_and_save_report(
        y_true, y_pred, class_names, outdir
    )

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, unique_labels, target_names, outdir)

    # Training history (if available)
    history_path = model_path.replace(".keras", "_history.json")
    plot_training_history(history_path, outdir)

    # Top errors
    plot_top_errors(model, test_ds, class_names, outdir)

    print(f"\nAll evaluation outputs saved to: {outdir}")
    return accuracy


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, help="Path to .keras model file")
    parser.add_argument("--data",   required=True, help="Path to split dataset folder")
    parser.add_argument("--outdir", default="eval_results")
    args = parser.parse_args()

    evaluate(args.model, args.data, args.outdir)
