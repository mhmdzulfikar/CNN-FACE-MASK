"""
Menyiapkan dataset Face Mask Detection (Kaggle - Pascal VOC XML) menjadi dataset
klasifikasi wajah yang terpotong (cropped) dan terbagi menjadi train/val/test.

Penting:
Pembagian data dilakukan berdasarkan FILE GAMBAR ASLI (group-level split),
bukan per potongan wajah, sehingga wajah dari satu foto yang sama tidak pernah
bocor (data leakage) antara training, validation, dan testing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config


def parse_xml_annotation(xml_path: Path) -> list[dict]:
    """Membaca file XML Pascal VOC dan mengembalikan daftar bounding box & label."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects: list[dict] = []

    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None:
            continue

        label = name_el.text.strip()
        if label not in config.CLASS_NAMES:
            continue

        xmin = int(float(bbox_el.find("xmin").text))
        ymin = int(float(bbox_el.find("ymin").text))
        xmax = int(float(bbox_el.find("xmax").text))
        ymax = int(float(bbox_el.find("ymax").text))

        objects.append(
            {
                "label": label,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )
    return objects


def determine_image_stratify_key(objects: list[dict]) -> str:
    """
    Menentukan label stratifikasi per gambar asli.
    Memprioritaskan kelas minoritas agar setiap split (train/val/test)
    memiliki representasi kelas langka (mask_weared_incorrect).
    """
    labels = {obj["label"] for obj in objects}
    if "mask_weared_incorrect" in labels:
        return "mask_weared_incorrect"
    if "without_mask" in labels:
        return "without_mask"
    return "with_mask"


def find_raw_dirs(data_dir: Path) -> tuple[Path, Path]:
    """Mencari folder images/ dan annotations/ secara fleksibel."""
    images_dir = data_dir / "images"
    annotations_dir = data_dir / "annotations"

    if images_dir.exists() and annotations_dir.exists():
        return images_dir, annotations_dir

    # Jika diekstrak bersarang satu level (mis. data/face-mask-detection/images)
    for sub in data_dir.iterdir():
        if sub.is_dir():
            if (sub / "images").exists() and (sub / "annotations").exists():
                return sub / "images", sub / "annotations"

    raise FileNotFoundError(
        f"Folder 'images/' dan 'annotations/' tidak ditemukan di '{data_dir}'.\n"
        "Pastikan dataset Kaggle (andrewmvd/face-mask-detection) sudah diekstrak ke:\n"
        f"  {data_dir / 'images'}\n"
        f"  {data_dir / 'annotations'}"
    )


def plot_class_distribution(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Menyimpan grafik distribusi kelas keseluruhan dan per split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    total_counts = summary_df["label"].value_counts().reindex(config.CLASS_NAMES, fill_value=0)
    colors = ["#f59e0b", "#22c55e", "#ef4444"]
    axes[0].bar(total_counts.index, total_counts.values, color=colors, width=0.55)
    axes[0].set_title("Distribusi Kelas Keseluruhan (Cropped Faces)")
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].tick_params(axis="x", rotation=15)
    for idx, val in enumerate(total_counts.values):
        axes[0].text(idx, val + max(total_counts.values) * 0.015, str(val), ha="center", fontweight="bold")

    ct = pd.crosstab(summary_df["split"], summary_df["label"]).reindex(
        index=["train", "val", "test"], columns=config.CLASS_NAMES, fill_value=0
    )
    ct.plot(kind="bar", ax=axes[1], color=colors, width=0.7)
    axes[1].set_title("Distribusi Kelas per Split (Anti Data Leakage)")
    axes[1].set_ylabel("Jumlah Sampel")
    axes[1].set_xlabel("Split")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Kelas", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def prepare_dataset(
    data_dir: Path,
    output_dir: Path,
    seed: int = config.SEED,
    min_box_size: int = 10,
) -> None:
    images_dir, annotations_dir = find_raw_dirs(data_dir)
    image_extensions = {".png", ".jpg", ".jpeg"}

    image_records: list[dict] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in image_extensions:
            continue
        xml_path = annotations_dir / f"{img_path.stem}.xml"
        if not xml_path.exists():
            continue

        objects = parse_xml_annotation(xml_path)
        if not objects:
            continue

        image_records.append(
            {
                "img_path": img_path,
                "xml_path": xml_path,
                "objects": objects,
                "strat_key": determine_image_stratify_key(objects),
            }
        )

    if not image_records:
        raise RuntimeError(f"Tidak ada pasangan gambar & XML valid ditemukan di {data_dir}.")

    print(f"Ditemukan {len(image_records)} gambar asli dengan anotasi valid.")

    # Split tingkat gambar: train vs (val + test)
    strat_keys = [r["strat_key"] for r in image_records]
    strat_counts = Counter(strat_keys)
    can_stratify = all(c >= 3 for c in strat_counts.values())

    temp_ratio = config.VAL_RATIO + config.TEST_RATIO
    train_recs, temp_recs = train_test_split(
        image_records,
        test_size=temp_ratio,
        random_state=seed,
        stratify=strat_keys if can_stratify else None,
    )

    # Split (val + test) menjadi val dan test
    relative_test_ratio = config.TEST_RATIO / temp_ratio
    temp_strat_keys = [r["strat_key"] for r in temp_recs]
    temp_strat_counts = Counter(temp_strat_keys)
    can_stratify_temp = all(c >= 2 for c in temp_strat_counts.values())

    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_strat_keys if can_stratify_temp else None,
    )

    splits = {"train": train_recs, "val": val_recs, "test": test_recs}

    # Bersihkan folder output sebelumnya agar tidak tercampur
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split_name in splits:
        for cls_name in config.CLASS_NAMES:
            (output_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    skipped_boxes = 0

    for split_name, records in splits.items():
        for rec in tqdm(records, desc=f"Cropping [{split_name}]"):
            img_path: Path = rec["img_path"]
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB")
                width, height = img_rgb.size

                for idx, obj in enumerate(rec["objects"]):
                    xmin = max(0, min(obj["xmin"], width - 1))
                    ymin = max(0, min(obj["ymin"], height - 1))
                    xmax = max(xmin + 1, min(obj["xmax"], width))
                    ymax = max(ymin + 1, min(obj["ymax"], height))

                    if (xmax - xmin) < min_box_size or (ymax - ymin) < min_box_size:
                        skipped_boxes += 1
                        continue

                    crop = img_rgb.crop((xmin, ymin, xmax, ymax))
                    out_name = f"{img_path.stem}_face{idx:02d}.png"
                    out_path = output_dir / split_name / obj["label"] / out_name
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(out_path)

                    metadata_rows.append(
                        {
                            "split": split_name,
                            "source_image": img_path.name,
                            "crop_path": str(out_path.relative_to(output_dir)),
                            "label": obj["label"],
                            "xmin": xmin,
                            "ymin": ymin,
                            "xmax": xmax,
                            "ymax": ymax,
                            "box_w": xmax - xmin,
                            "box_h": ymax - ymin,
                        }
                    )

    meta_df = pd.DataFrame(metadata_rows)
    meta_csv_path = output_dir / "metadata.csv"
    meta_df.to_csv(meta_csv_path, index=False)

    # Verifikasi tidak ada source_image yang bocor antar split
    train_imgs = set(meta_df.loc[meta_df["split"] == "train", "source_image"])
    val_imgs = set(meta_df.loc[meta_df["split"] == "val", "source_image"])
    test_imgs = set(meta_df.loc[meta_df["split"] == "test", "source_image"])
    assert train_imgs.isdisjoint(val_imgs), "Data leakage terdeteksi antara train dan val!"
    assert train_imgs.isdisjoint(test_imgs), "Data leakage terdeteksi antara train dan test!"
    assert val_imgs.isdisjoint(test_imgs), "Data leakage terdeteksi antara val dan test!"

    split_summary = {
        "seed": seed,
        "ratios": {
            "train": config.TRAIN_RATIO,
            "val": config.VAL_RATIO,
            "test": config.TEST_RATIO,
        },
        "skipped_small_boxes": skipped_boxes,
        "num_source_images": {
            "train": len(train_imgs),
            "val": len(val_imgs),
            "test": len(test_imgs),
        },
        "num_cropped_faces": {
            split: int((meta_df["split"] == split).sum()) for split in ["train", "val", "test"]
        },
        "class_counts_per_split": {
            split: {
                cls: int(((meta_df["split"] == split) & (meta_df["label"] == cls)).sum())
                for cls in config.CLASS_NAMES
            }
            for split in ["train", "val", "test"]
        },
    }

    summary_json_path = output_dir / "split_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)

    plot_path = config.OUTPUTS_DIR / "eda_class_distribution.png"
    plot_class_distribution(meta_df, plot_path)

    print("\n=== Ringkasan Persiapan Dataset ===")
    print(f"Total cropped faces : {len(meta_df)} (box terlalu kecil dilewati: {skipped_boxes})")
    print(f"Train : {split_summary['num_source_images']['train']} gambar asli -> {split_summary['num_cropped_faces']['train']} wajah")
    print(f"Val   : {split_summary['num_source_images']['val']} gambar asli -> {split_summary['num_cropped_faces']['val']} wajah")
    print(f"Test  : {split_summary['num_source_images']['test']} gambar asli -> {split_summary['num_cropped_faces']['test']} wajah")
    print("\nDistribusi kelas per split:")
    print(pd.crosstab(meta_df["split"], meta_df["label"]).reindex(index=["train", "val", "test"], columns=config.CLASS_NAMES, fill_value=0))
    print(f"\nMetadata tersimpan di : {meta_csv_path}")
    print(f"Ringkasan tersimpan di: {summary_json_path}")
    print(f"Grafik EDA tersimpan  : {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Face Mask Detection dataset (anti data leakage).")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="Path folder dataset mentah (berisi images/ dan annotations/).")
    parser.add_argument("--output-dir", type=Path, default=config.PROCESSED_DIR, help="Path folder output dataset hasil crop & split.")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed untuk reproducibility.")
    args = parser.parse_args()

    prepare_dataset(args.data_dir, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
