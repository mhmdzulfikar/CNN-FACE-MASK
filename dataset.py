"""Utilitas PyTorch Dataset, transformasi, dan perhitungan class weights."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config


def get_transforms(image_size: int = config.IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Transformasi training (dengan augmentasi) dan evaluasi (tanpa augmentasi).
    Menggunakan normalisasi ImageNet agar sesuai dengan backbone pretrained.
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=30),
            transforms.RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.85, 1.15), shear=12),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.35),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.3, 1.2))], p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


def compute_class_weights(
    dataset: datasets.ImageFolder,
    device: torch.device,
    power: float = 0.5,
) -> torch.Tensor:
    """
    Menghitung bobot kelas invers-frekuensi berpangkat (`power`) untuk menangani
    class imbalance tanpa membuat probabilitas kelas mayoritas terlalu tertekan.
    - power=1.0 : invers-frekuensi penuh (sangat agresif pada mask_weared_incorrect)
    - power=0.5 : sqrt invers-frekuensi (lebih seimbang & terkalibrasi)
    """
    counts = Counter(dataset.targets)
    total = len(dataset.targets)
    num_classes = len(dataset.classes)
    raw_weights = [(total / (num_classes * max(counts.get(i, 1), 1))) ** power for i in range(num_classes)]
    mean_w = sum(raw_weights) / num_classes
    norm_weights = [w / mean_w for w in raw_weights]
    return torch.tensor(norm_weights, dtype=torch.float32, device=device)


def create_dataloaders(
    processed_dir: Path = config.PROCESSED_DIR,
    batch_size: int = config.BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, datasets.ImageFolder], list[str]]:
    """Membuat DataLoader untuk split train, val, dan test."""
    train_tf, eval_tf = get_transforms(image_size=image_size)

    split_datasets = {
        "train": datasets.ImageFolder(processed_dir / "train", transform=train_tf),
        "val": datasets.ImageFolder(processed_dir / "val", transform=eval_tf),
        "test": datasets.ImageFolder(processed_dir / "test", transform=eval_tf),
    }

    classes = split_datasets["train"].classes

    dataloaders = {
        "train": DataLoader(
            split_datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            split_datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            split_datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    return dataloaders, split_datasets, classes
