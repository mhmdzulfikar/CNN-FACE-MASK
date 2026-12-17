"""
Melatih detektor kepala/wajah murni PyTorch (SSDLite320-MobileNetV3, BUKAN YOLO)
langsung pada foto utuh (termasuk foto ramai) menggunakan anotasi Pascal VOC XML.

Mendukung:
- Foto utuh dari data/images/ + data/annotations/
- Folder tambahan khusus foto ramai: data/crowded/ (opsional: images/+annotations/ atau sejajar)
- Oversampling otomatis untuk foto ramai (>= 4 wajah) agar detektor lebih kuat pada kerumunan.
"""

from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms import functional as TF
from tqdm import tqdm

import config


FACE_LABELS = {"with_mask", "without_mask", "mask_weared_incorrect", "face", "head"}


def parse_boxes_from_xml(xml_path: Path) -> list[list[float]]:
    """
    Membaca koordinat wajah/kepala dari file Pascal VOC XML.
    Jika ada <object><name>not_face</name> atau <name>background</name>,
    kotak tersebut diabaikan agar otomatis menjadi contoh negatif (hard negative)
    seperti baju putih, kerah, atau objek mirip masker.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: list[list[float]] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        label = name_el.text.strip().lower() if name_el is not None and name_el.text else "face"
        if label not in FACE_LABELS:
            # Contoh: 'not_face' atau 'background' -> sengaja tidak dimasukkan sebagai wajah
            continue

        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        x1 = float(bbox.find("xmin").text)
        y1 = float(bbox.find("ymin").text)
        x2 = float(bbox.find("xmax").text)
        y2 = float(bbox.find("ymax").text)
        if x2 > x1 + 4 and y2 > y1 + 4:
            boxes.append([x1, y1, x2, y2])
    return boxes


def collect_detection_records(
    include_all: bool = False,
    crowd_min_faces: int = 4,
    crowd_repeat: int = 2,
) -> tuple[list[tuple[Path, list[list[float]]]], list[tuple[Path, list[list[float]]]]]:
    """Mengumpulkan pasangan (image_path, boxes) untuk train dan val."""
    train_images_allowed: set[str] | None = None
    val_images_allowed: set[str] = set()

    meta_csv = config.PROCESSED_DIR / "metadata.csv"
    if not include_all and meta_csv.exists():
        df = pd.read_csv(meta_csv)
        train_images_allowed = set(df.loc[df["split"] == "train", "source_image"])
        val_images_allowed = set(df.loc[df["split"] == "val", "source_image"])

    train_records: list[tuple[Path, list[list[float]]]] = []
    val_records: list[tuple[Path, list[list[float]]]] = []
    exts = {".png", ".jpg", ".jpeg"}

    # 1. Dataset utama (data/images & data/annotations)
    if config.RAW_IMAGES_DIR.exists() and config.RAW_ANNOTATIONS_DIR.exists():
        for img_path in sorted(config.RAW_IMAGES_DIR.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            xml_path = config.RAW_ANNOTATIONS_DIR / f"{img_path.stem}.xml"
            if not xml_path.exists():
                continue
            boxes = parse_boxes_from_xml(xml_path)
            if not boxes:
                continue

            if train_images_allowed is not None:
                if img_path.name in val_images_allowed:
                    val_records.append((img_path, boxes))
                    continue
                if img_path.name not in train_images_allowed:
                    # Jangan sentuh data test agar tetap bebas leakage
                    continue

            repeat = crowd_repeat if len(boxes) >= crowd_min_faces else 1
            for _ in range(repeat):
                train_records.append((img_path, boxes))

    # 2. Folder tambahan khusus foto ramai (data/crowded/)
    crowded_dir = config.DATA_DIR / "crowded"
    if crowded_dir.exists():
        c_img_dir = crowded_dir / "images" if (crowded_dir / "images").exists() else crowded_dir
        c_ann_dir = crowded_dir / "annotations" if (crowded_dir / "annotations").exists() else crowded_dir
        added_crowded = 0
        for img_path in sorted(c_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in exts:
                continue
            xml_path = c_ann_dir / f"{img_path.stem}.xml"
            if not xml_path.exists():
                continue
            boxes = parse_boxes_from_xml(xml_path)
            if not boxes:
                continue
            added_crowded += 1
            for _ in range(crowd_repeat):
                train_records.append((img_path, boxes))
        if added_crowded:
            print(f"Menambahkan {added_crowded} foto ramai dari {crowded_dir}")

    return train_records, val_records


class FaceDetectionDataset(Dataset):
    """Dataset PyTorch untuk SSDLite320 (1 kelas: face)."""

    def __init__(self, records: list[tuple[Path, list[list[float]]]], is_train: bool = True) -> None:
        self.records = records
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        img_path, raw_boxes = self.records[idx]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes = torch.tensor(raw_boxes, dtype=torch.float32)
        # Clamp agar selalu valid di dalam dimensi gambar
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)

        # Random horizontal flip untuk augmentasi arah kepala kiri/kanan
        if self.is_train and torch.rand(1).item() < 0.5:
            img = TF.hflip(img)
            old_x1 = boxes[:, 0].clone()
            old_x2 = boxes[:, 2].clone()
            boxes[:, 0] = w - old_x2
            boxes[:, 2] = w - old_x1

        img_tensor = TF.to_tensor(img)
        labels = torch.ones((boxes.shape[0],), dtype=torch.int64)  # kelas 1 = face (0 = background)
        target = {"boxes": boxes, "labels": labels}
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_ssdlite_detector(num_classes: int = 2, pretrained_backbone: bool = True):
    """Membangun SSDLite320-MobileNetV3 (num_classes=2: background + face)."""
    weights_backbone = "DEFAULT" if pretrained_backbone else None
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        num_classes=num_classes,
        weights_backbone=weights_backbone,
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch SSDLite320 head/face detector on crowded images.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--crowd-min-faces", type=int, default=4, help="Minimal wajah agar foto dianggap ramai & di-oversample.")
    parser.add_argument("--crowd-repeat", type=int, default=2, help="Pengulangan foto ramai per epoch.")
    parser.add_argument("--include-all", action="store_true", help="Gunakan seluruh foto di data/images/ (termasuk test).")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_records, val_records = collect_detection_records(
        include_all=args.include_all,
        crowd_min_faces=args.crowd_min_faces,
        crowd_repeat=args.crowd_repeat,
    )
    if not train_records:
        raise RuntimeError("Tidak ada data gambar & XML yang ditemukan untuk training detektor.")

    print(f"Device        : {device}")
    print(f"Train records : {len(train_records)} (foto ramai >= {args.crowd_min_faces} wajah diulang {args.crowd_repeat}x)")
    print(f"Val records   : {len(val_records)}")

    train_ds = FaceDetectionDataset(train_records, is_train=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=len(train_ds) > args.batch_size,
    )

    val_loader = None
    if val_records:
        val_ds = FaceDetectionDataset(val_records, is_train=False)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=len(val_ds) > args.batch_size,
        )

    model = build_ssdlite_detector(num_classes=2, pretrained_backbone=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)

    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.CHECKPOINTS_DIR / "face_detector_ssdlite.pt"
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}", leave=False):
            if len(images) < 2:
                continue
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / max(len(train_loader), 1)
        metric_loss = avg_train_loss

        val_msg = ""
        if val_loader is not None:
            # SSDLite mengembalikan loss hanya dalam mode train(); gunakan no_grad untuk ukur loss val
            val_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    if len(images) < 2:
                        continue
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    val_loss += sum(loss_dict.values()).item()
            avg_val_loss = val_loss / max(len(val_loader), 1)
            metric_loss = avg_val_loss
            val_msg = f" | Val Loss: {avg_val_loss:.4f}"

        marker = ""
        if metric_loss < best_loss:
            best_loss = metric_loss
            torch.save({"model_state_dict": model.state_dict(), "arch": "ssdlite320_mobilenet_v3_large"}, ckpt_path)
            marker = "  <-- BEST"

        print(f"Epoch {epoch:02d}/{args.epochs:02d} ({time.time() - t0:.1f}s) | Train Loss: {avg_train_loss:.4f}{val_msg}{marker}")

    print(f"\nSelesai! Detektor tersimpan di: {ckpt_path}")
    print("predict.py dan app.py otomatis akan memakai detektor ini jika file checkpoint tersedia.")


if __name__ == "__main__":
    main()
