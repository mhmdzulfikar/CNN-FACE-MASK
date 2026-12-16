"""
Skrip inferensi untuk memprediksi penggunaan masker pada gambar baru.

Mendukung dua mode:
1. Default (deteksi otomatis wajah dengan OpenCV Haar Cascade, lalu klasifikasi tiap wajah).
2. --crop-mode : anggap seluruh gambar input sudah berupa potongan satu wajah.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

import config
from evaluate import load_checkpoint


def build_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


DNN_DIR = config.BASE_DIR / "models_cache" / "face_detector"
DNN_PROTOTXT = DNN_DIR / "deploy.prototxt"
DNN_CAFFEMODEL = DNN_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

_DNN_NET_CACHE: dict[str, cv2.dnn.Net | None] = {"net": None}


def _run_dnn_once(net: cv2.dnn.Net, image_bgr: np.ndarray, conf_threshold: float) -> list[tuple[int, int, int, int]]:
    h, w = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    boxes: list[tuple[int, int, int, int]] = []
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < conf_threshold:
            continue
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        if (x2 - x1) >= 20 and (y2 - y1) >= 20:
            boxes.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
    return boxes


def _rotate_box_back(
    box: tuple[int, int, int, int], inv_mat: np.ndarray, orig_w: int, orig_h: int
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], dtype=np.float32)
    ones = np.ones((4, 1), dtype=np.float32)
    pts = np.hstack([corners, ones]) @ inv_mat.T
    x1 = max(0, int(np.floor(pts[:, 0].min())))
    y1 = max(0, int(np.floor(pts[:, 1].min())))
    x2 = min(orig_w, int(np.ceil(pts[:, 0].max())))
    y2 = min(orig_h, int(np.ceil(pts[:, 1].max())))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def detect_faces_dnn(image_rgb: np.ndarray, conf_threshold: float = 0.40) -> list[tuple[int, int, int, int]]:
    """
    Deteksi bounding box wajah (x, y, w, h) menggunakan OpenCV DNN Res10 SSD.
    Mendukung berbagai posisi kepala (lurus, miring kiri/kanan, atas/bawah);
    jika tidak terdeteksi tegak, mencoba rotasi ±25° secara otomatis.
    """
    if not (DNN_PROTOTXT.exists() and DNN_CAFFEMODEL.exists()):
        return []

    if _DNN_NET_CACHE["net"] is None:
        _DNN_NET_CACHE["net"] = cv2.dnn.readNetFromCaffe(str(DNN_PROTOTXT), str(DNN_CAFFEMODEL))

    net = _DNN_NET_CACHE["net"]
    h, w = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    boxes = _run_dnn_once(net, image_bgr, conf_threshold)
    if boxes:
        return boxes

    # Pass kedua: coba rotasi ±25° untuk kepala yang sangat miring ke kiri/kanan
    center = (w / 2.0, h / 2.0)
    for angle in (-25, 25):
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        inv_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated = cv2.warpAffine(image_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        rot_boxes = _run_dnn_once(net, rotated, conf_threshold)
        if rot_boxes:
            return [_rotate_box_back(b, inv_mat, w, h) for b in rot_boxes]

    return []


def detect_faces_haar(image_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Fallback: deteksi bounding box wajah (x, y, w, h) menggunakan OpenCV Haar Cascade."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def detect_faces(image_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Gunakan OpenCV DNN SSD terlebih dahulu, fallback ke Haar Cascade jika tidak tersedia."""
    if DNN_PROTOTXT.exists() and DNN_CAFFEMODEL.exists():
        return detect_faces_dnn(image_rgb)
    return detect_faces_haar(image_rgb)


def predict_single_crop(
    model: torch.nn.Module,
    crop_pil: Image.Image,
    transform: transforms.Compose,
    classes: list[str],
    device: torch.device,
) -> tuple[str, float, dict[str, float]]:
    tensor = transform(crop_pil.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    best_idx = int(np.argmax(probs))
    prob_map = {cls: float(probs[i]) for i, cls in enumerate(classes)}
    return classes[best_idx], float(probs[best_idx]), prob_map


def predict_image(
    image_pil: Image.Image,
    model: torch.nn.Module,
    classes: list[str],
    image_size: int,
    device: torch.device,
    crop_mode: bool = False,
) -> tuple[Image.Image, list[dict]]:
    """Menjalankan prediksi pada gambar PIL dan mengembalikan (gambar_beranotasi, hasil)."""
    rgb_pil = image_pil.convert("RGB")
    transform = build_eval_transform(image_size)
    draw = ImageDraw.Draw(rgb_pil)
    results: list[dict] = []

    if crop_mode:
        label, conf, probs = predict_single_crop(model, rgb_pil, transform, classes, device)
        results.append(
            {
                "bbox": (0, 0, rgb_pil.width, rgb_pil.height),
                "label": label,
                "label_id": config.CLASS_LABELS_ID.get(label, label),
                "confidence": conf,
                "probabilities": probs,
            }
        )
        return rgb_pil, results

    image_np = np.array(rgb_pil)
    boxes = detect_faces(image_np)

    # Fallback: jika wajah tidak terdeteksi Haar Cascade (mis. karena masker tebal),
    # klasifikasikan seluruh gambar sebagai satu wajah.
    if not boxes:
        label, conf, probs = predict_single_crop(model, rgb_pil, transform, classes, device)
        results.append(
            {
                "bbox": (0, 0, rgb_pil.width, rgb_pil.height),
                "label": label,
                "label_id": config.CLASS_LABELS_ID.get(label, label),
                "confidence": conf,
                "probabilities": probs,
                "note": "Wajah penuh tidak terdeteksi otomatis; mengklasifikasikan seluruh gambar.",
            }
        )
        return rgb_pil, results

    for x, y, w, h in boxes:
        # Padding kecil agar area dagu/masker masuk tanpa terlalu banyak background
        pad_x = int(w * 0.05)
        pad_y = int(h * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(rgb_pil.width, x + w + pad_x)
        y2 = min(rgb_pil.height, y + h + pad_y)

        crop = rgb_pil.crop((x1, y1, x2, y2))
        label, conf, probs = predict_single_crop(model, crop, transform, classes, device)
        color = config.CLASS_COLORS_RGB.get(label, (59, 130, 246))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f"{config.CLASS_LABELS_ID.get(label, label)} ({conf * 100:.1f}%)"
        text_y = max(0, y1 - 18)
        draw.rectangle([x1, text_y, x1 + len(text) * 7, text_y + 18], fill=color)
        draw.text((x1 + 4, text_y + 3), text, fill=(255, 255, 255))

        results.append(
            {
                "bbox": (x1, y1, x2, y2),
                "label": label,
                "label_id": config.CLASS_LABELS_ID.get(label, label),
                "confidence": conf,
                "probabilities": probs,
            }
        )

    return rgb_pil, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict face mask category on a new image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Path gambar hasil anotasi.")
    parser.add_argument("--crop-mode", action="store_true", help="Gunakan jika gambar sudah berupa crop satu wajah.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, arch, image_size = load_checkpoint(args.checkpoint, device)

    img = Image.open(args.image).convert("RGB")
    annotated, results = predict_image(img, model, classes, image_size, device, crop_mode=args.crop_mode)

    print(f"\nModel  : {arch} ({args.checkpoint})")
    print(f"Gambar : {args.image}")
    for i, r in enumerate(results, start=1):
        print(f"  [{i}] {r['label_id']} ({r['label']}) - confidence: {r['confidence'] * 100:.2f}%")
        if "note" in r:
            print(f"      Catatan: {r['note']}")

    output_path = args.output or (config.OUTPUTS_DIR / f"pred_{args.image.stem}.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path)
    print(f"Hasil anotasi tersimpan di: {output_path}")


if __name__ == "__main__":
    main()
