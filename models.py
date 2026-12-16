"""
Definisi arsitektur model:
1. SimpleCNN     : Baseline CNN dari nol (untuk perbandingan dengan Transfer Learning).
2. ResNet34      : Transfer Learning berbasis ResNet34 (perbaikan dari notebook Kaggle).
3. MobileNetV2   : Transfer Learning ringan (cocok untuk CPU / demonstrasi cepat).

Catatan perbaikan bug dari notebook Kaggle:
Pada notebook awal tertulis:
    model.fc.out_features = last_layer   # SALAH: tidak mengganti layer linear!
Di sini layer klasifikasi akhir diganti secara benar:
    model.fc = nn.Linear(in_features, num_classes)
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """CNN sederhana sebagai baseline pembanding."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Global pooling agar fleksibel terhadap ukuran input
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(
    arch: str = "resnet34",
    num_classes: int = 3,
    pretrained: bool = True,
    freeze_mode: str = "partial",
) -> nn.Module:
    """
    Membangun model berdasarkan nama arsitektur.

    Args:
        arch: 'simple_cnn', 'resnet34', atau 'mobilenet_v2'
        num_classes: jumlah kelas output (default: 3)
        pretrained: gunakan bobot ImageNet (hanya untuk model transfer learning)
        freeze_mode:
            - 'head'    : bekukan seluruh backbone, latih hanya classifier head
            - 'partial' : bekukan layer awal, fine-tune blok terakhir + classifier head
            - 'none'    : latih seluruh layer (full fine-tuning)
    """
    arch = arch.lower()

    if arch == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)

    if arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)

        if freeze_mode in ("head", "partial"):
            for param in model.parameters():
                param.requires_grad = False

        if freeze_mode == "partial":
            # Buka layer4 (residual block terakhir) untuk fine-tuning
            for param in model.layer4.parameters():
                param.requires_grad = True

        # Perbaikan utama: ganti seluruh layer model.fc
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)

        if freeze_mode in ("head", "partial"):
            for param in model.parameters():
                param.requires_grad = False

        if freeze_mode == "partial":
            # Buka 3 inverted residual blocks terakhir
            for param in model.features[-3:].parameters():
                param.requires_grad = True

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Arsitektur tidak dikenal: '{arch}'. Pilih: simple_cnn, resnet34, mobilenet_v2.")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Mengembalikan (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
