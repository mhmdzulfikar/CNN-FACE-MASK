"""
Mengunduh dataset Face Mask Detection dari Kaggle menggunakan kagglehub
dan menyalin folder images/ serta annotations/ ke folder data/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

import config


def main() -> None:
    print("Mengunduh / mengecek cache dataset 'andrewmvd/face-mask-detection'...")
    dataset_path = Path(kagglehub.dataset_download("andrewmvd/face-mask-detection"))
    print(f"Lokasi cache dataset: {dataset_path}")

    for folder_name in ("images", "annotations"):
        src = dataset_path / folder_name
        dst = config.DATA_DIR / folder_name
        if not src.exists():
            raise FileNotFoundError(f"Folder '{folder_name}' tidak ditemukan di {dataset_path}")

        if dst.exists():
            print(f"Folder sudah ada, melewati penyalinan: {dst}")
        else:
            print(f"Menyalin {src} -> {dst} ...")
            shutil.copytree(src, dst)

    n_img = len(list((config.DATA_DIR / "images").glob("*")))
    n_ann = len(list((config.DATA_DIR / "annotations").glob("*.xml")))
    print(f"\nSelesai! data/images: {n_img} file | data/annotations: {n_ann} file XML")
    print("Langkah berikutnya:\n  python prepare_dataset.py")


if __name__ == "__main__":
    main()
