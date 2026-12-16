"""
Evaluasi model pada data TESTING yang terpisah dari training & validation.

Menghasilkan:
- Metrik: Accuracy, Precision, Recall, F1-Score (macro & weighted)
- Classification report per kelas (disimpan sebagai JSON & dicetak ke terminal)
- Confusion Matrix PNG
- Grid contoh prediksi benar & salah (error analysis) PNG
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from dataset import create_dataloaders
from models import build_model


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str], str, int]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    classes = ckpt["classes"]
    image_size = ckpt.get("image_size", config.IMAGE_SIZE)

    model = build_model(arch=arch, num_classes=len(classes), pretrained=False, freeze_mode="none")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes, arch, image_size


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], arch: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Sebenarnya")
    ax.set_title(f"Confusion Matrix (Test Set) - {arch}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_sample_predictions(
    samples: list[tuple[str, int, int, float]],
    classes: list[str],
    title: str,
    output_path: Path,
    max_items: int = 12,
) -> None:
    if not samples:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chosen = samples[:max_items]
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for idx, (img_path, y_true, y_pred, conf) in enumerate(chosen):
        img = Image.open(img_path).convert("RGB")
        axes[idx].imshow(img)
        color = "#16a34a" if y_true == y_pred else "#dc2626"
        axes[idx].set_title(
            f"True: {classes[y_true]}\nPred: {classes[y_pred]} ({conf * 100:.1f}%)",
            fontsize=8.5,
            color=color,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Face Mask Detection model on test set.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path file checkpoint (.pt).")
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, arch, image_size = load_checkpoint(args.checkpoint, device)

    dataloaders, split_datasets, _ = create_dataloaders(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        image_size=image_size,
        num_workers=0,
    )
    test_loader = dataloaders["test"]
    test_samples = split_datasets["test"].samples

    y_true: list[int] = []
    y_pred: list[int] = []
    y_conf: list[float] = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())
            y_conf.extend(confs.cpu().tolist())

    acc = accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report_text = classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    print(f"\n=== Hasil Evaluasi Data TESTING ({arch}) ===")
    print(f"Checkpoint        : {args.checkpoint}")
    print(f"Jumlah data uji   : {len(y_true)}")
    print(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro    -> Precision: {prec_m:.4f} | Recall: {rec_m:.4f} | F1-Score: {f1_m:.4f}")
    print(f"Weighted -> Precision: {prec_w:.4f} | Recall: {rec_w:.4f} | F1-Score: {f1_w:.4f}")
    print("\nClassification Report:")
    print(report_text)

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = config.OUTPUTS_DIR / f"{arch}_confusion_matrix.png"
    plot_confusion_matrix(cm, classes, arch, cm_path)

    correct_samples = []
    error_samples = []
    for (img_path, _), t, p, c in zip(test_samples, y_true, y_pred, y_conf):
        if t == p:
            correct_samples.append((img_path, t, p, c))
        else:
            error_samples.append((img_path, t, p, c))

    correct_path = config.OUTPUTS_DIR / f"{arch}_sample_correct.png"
    errors_path = config.OUTPUTS_DIR / f"{arch}_sample_errors.png"
    plot_sample_predictions(correct_samples, classes, f"Contoh Prediksi Benar - {arch}", correct_path)
    plot_sample_predictions(error_samples, classes, f"Analisis Kesalahan Prediksi - {arch}", errors_path)

    metrics_path = config.OUTPUTS_DIR / f"{arch}_test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch": arch,
                "checkpoint": str(args.checkpoint),
                "num_test_samples": len(y_true),
                "accuracy": round(float(acc), 6),
                "macro": {
                    "precision": round(float(prec_m), 6),
                    "recall": round(float(rec_m), 6),
                    "f1": round(float(f1_m), 6),
                },
                "weighted": {
                    "precision": round(float(prec_w), 6),
                    "recall": round(float(rec_w), 6),
                    "f1": round(float(f1_w), 6),
                },
                "num_errors": len(error_samples),
                "confusion_matrix": cm.tolist(),
                "classification_report": report_dict,
            },
            f,
            indent=2,
        )

    print(f"Confusion Matrix  : {cm_path}")
    print(f"Metrik JSON       : {metrics_path}")
    print(f"Contoh benar      : {correct_path}")
    if error_samples:
        print(f"Contoh kesalahan  : {errors_path} ({len(error_samples)} sampel salah)")


if __name__ == "__main__":
    main()
