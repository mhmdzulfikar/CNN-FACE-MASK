"""
Skrip training & validasi model deteksi masker wajah.

Fitur:
- Mendukung 'resnet34', 'mobilenet_v2', dan baseline 'simple_cnn'
- Memindahkan model & batch ke device yang tersedia (CUDA jika ada, jika tidak CPU)
- Menggunakan class weights opsional untuk menangani class imbalance
- Menyimpan checkpoint terbaik berdasarkan validation macro-F1 (lebih adil pada kelas tidak seimbang)
- Menyimpan kurva training/validation (loss & accuracy) dan riwayat metrik JSON
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from tqdm import tqdm

import config
from dataset import compute_class_weights, create_dataloaders
from models import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    is_train: bool,
) -> tuple[float, float, float]:
    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    desc = "Train" if is_train else "Val  "

    with context:
        for inputs, labels in tqdm(dataloader, desc=desc, leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    total_samples = len(dataloader.dataset)
    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = sum(p == t for p, t in zip(all_preds, all_labels)) / max(total_samples, 1)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1


def plot_training_curves(history: dict, arch: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{arch} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Acc")
    axes[1].set_title(f"{arch} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["train_f1"], marker="o", label="Train Macro-F1")
    axes[2].plot(epochs, history["val_f1"], marker="s", label="Val Macro-F1")
    axes[2].set_title(f"{arch} - Macro F1-Score")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Face Mask Detection model.")
    parser.add_argument("--arch", type=str, default="resnet34", choices=["simple_cnn", "resnet34", "mobilenet_v2"])
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--freeze-mode", type=str, default="partial", choices=["head", "partial", "none"])
    parser.add_argument("--no-pretrained", action="store_true", help="Nonaktifkan bobot ImageNet (mis. offline).")
    parser.add_argument("--no-class-weights", action="store_true", help="Nonaktifkan pembobotan kelas pada loss.")
    parser.add_argument("--weight-power", type=float, default=0.5, help="Pangkat bobot kelas (0.5=sqrt seimbang, 1.0=agresif).")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device      : {device}")
    print(f"Arsitektur  : {args.arch} (freeze_mode={args.freeze_mode}, pretrained={not args.no_pretrained})")

    dataloaders, split_datasets, classes = create_dataloaders(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        image_size=config.IMAGE_SIZE,
        num_workers=args.num_workers,
    )
    print(f"Kelas ({len(classes)}) : {classes}")
    print(
        f"Sampel      : train={len(split_datasets['train'])}, "
        f"val={len(split_datasets['val'])}, test={len(split_datasets['test'])}"
    )

    model = build_model(
        arch=args.arch,
        num_classes=len(classes),
        pretrained=not args.no_pretrained,
        freeze_mode=args.freeze_mode,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Parameter   : total={total_params:,} | trainable={trainable_params:,}")

    class_weights = None
    if not args.no_class_weights:
        class_weights = compute_class_weights(split_datasets["train"], device, power=args.weight_power)
        print(f"ClassWeight : {[round(w, 3) for w in class_weights.tolist()]} (power={args.weight_power})")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_only = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_only, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = config.CHECKPOINTS_DIR / f"{args.arch}_best.pt"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
    }
    best_val_f1 = -1.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        train_loss, train_acc, train_f1 = run_one_epoch(
            model, dataloaders["train"], criterion, optimizer, device, is_train=True
        )
        val_loss, val_acc, val_f1 = run_one_epoch(
            model, dataloaders["val"], criterion, None, device, is_train=False
        )
        scheduler.step(val_f1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]
        marker = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "arch": args.arch,
                    "classes": classes,
                    "image_size": config.IMAGE_SIZE,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                    "freeze_mode": args.freeze_mode,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            marker = "  <-- BEST"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({time.time() - ep_start:.1f}s) | "
            f"LR {current_lr:.2e} | "
            f"Train L:{train_loss:.4f} A:{train_acc:.4f} F1:{train_f1:.4f} | "
            f"Val L:{val_loss:.4f} A:{val_acc:.4f} F1:{val_f1:.4f}{marker}"
        )

    total_time = time.time() - start_time
    history_path = config.OUTPUTS_DIR / f"{args.arch}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch": args.arch,
                "device": str(device),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "freeze_mode": args.freeze_mode,
                "use_class_weights": not args.no_class_weights,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "total_time_sec": round(total_time, 2),
                "history": history,
            },
            f,
            indent=2,
        )

    curve_path = config.OUTPUTS_DIR / f"{args.arch}_training_curves.png"
    plot_training_curves(history, args.arch, curve_path)

    print("\nTraining selesai!")
    print(f"Waktu total       : {total_time:.1f} detik")
    print(f"Best Val Macro-F1 : {best_val_f1:.4f} (epoch {best_epoch})")
    print(f"Checkpoint        : {best_ckpt_path}")
    print(f"Kurva training    : {curve_path}")
    print(f"Riwayat JSON      : {history_path}")
    print(f"\nLangkah berikutnya (evaluasi pada data TESTING terpisah):")
    print(f"  python evaluate.py --checkpoint {best_ckpt_path}")


if __name__ == "__main__":
    main()
