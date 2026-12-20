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
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as TF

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

SSDLITE_CKPT = config.CHECKPOINTS_DIR / "face_detector_ssdlite.pt"
_DNN_NET_CACHE: dict[str, cv2.dnn.Net | None] = {"net": None}
_SSDLITE_CACHE: dict[str, torch.nn.Module | None] = {"model": None}


def _run_dnn_once(
    net: cv2.dnn.Net, image_bgr: np.ndarray, conf_threshold: float
) -> list[tuple[int, int, int, int, float]]:
    h, w = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    boxes: list[tuple[int, int, int, int, float]] = []
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < conf_threshold:
            continue
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        if (x2 - x1) >= 14 and (y2 - y1) >= 14:
            boxes.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1), confidence))
    return boxes


def _rotate_box_back(
    box: tuple[int, int, int, int, float], inv_mat: np.ndarray, orig_w: int, orig_h: int
) -> tuple[int, int, int, int, float]:
    x, y, w, h, conf = box
    corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], dtype=np.float32)
    ones = np.ones((4, 1), dtype=np.float32)
    pts = np.hstack([corners, ones]) @ inv_mat.T
    x1 = max(0, int(np.floor(pts[:, 0].min())))
    y1 = max(0, int(np.floor(pts[:, 1].min())))
    x2 = min(orig_w, int(np.ceil(pts[:, 0].max())))
    y2 = min(orig_h, int(np.ceil(pts[:, 1].max())))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1), conf)


def _scan_grid_tiles(
    net: cv2.dnn.Net,
    image_bgr: np.ndarray,
    grid_n: int,
    overlap: float,
    conf_threshold: float,
) -> list[tuple[int, int, int, int, float]]:
    """Membagi gambar menjadi grid tumpang-tindih (multi-scale tiling) agar wajah kecil tetap terdeteksi."""
    h, w = image_bgr.shape[:2]
    tile_w = int(np.ceil(w / (grid_n - overlap * (grid_n - 1))))
    tile_h = int(np.ceil(h / (grid_n - overlap * (grid_n - 1))))
    step_x = max(1, int(tile_w * (1.0 - overlap)))
    step_y = max(1, int(tile_h * (1.0 - overlap)))

    xs = sorted({min(i * step_x, max(0, w - tile_w)) for i in range(grid_n)})
    ys = sorted({min(j * step_y, max(0, h - tile_h)) for j in range(grid_n)})

    collected: list[tuple[int, int, int, int, float]] = []
    for y0 in ys:
        for x0 in xs:
            x1_tile = min(w, x0 + tile_w)
            y1_tile = min(h, y0 + tile_h)
            tile = image_bgr[y0:y1_tile, x0:x1_tile]
            if tile.size == 0:
                continue
            for bx, by, bw, bh, conf in _run_dnn_once(net, tile, conf_threshold):
                collected.append((x0 + bx, y0 + by, bw, bh, conf))
    return collected


def _apply_nms(
    boxes_with_conf: list[tuple[int, int, int, int, float]],
    conf_threshold: float,
    nms_threshold: float = 0.35,
    contain_threshold: float = 0.80,
) -> list[tuple[int, int, int, int]]:
    """
    Non-Maximum Suppression (NMS) + Containment Suppression:
    Menggabungkan kotak duplikat maupun kotak sebagian (mis. setengah wajah di dalam kotak utama).
    """
    if not boxes_with_conf:
        return []
    rects = [[max(0, int(x)), max(0, int(y)), max(1, int(w)), max(1, int(h))] for (x, y, w, h, _) in boxes_with_conf]
    scores = [float(conf) for (_, _, _, _, conf) in boxes_with_conf]
    indices = cv2.dnn.NMSBoxes(rects, scores, conf_threshold, nms_threshold)
    if len(indices) == 0:
        # fallback manual bila OpenCV NMS kosong tapi kandidat ada
        indices = list(range(len(rects)))

    kept_idx = sorted(np.array(indices).reshape(-1).tolist(), key=lambda i: scores[i], reverse=True)
    final_boxes: list[tuple[int, int, int, int]] = []

    for i in kept_idx:
        x, y, w, h = rects[i]
        area_i = max(1, w * h)
        should_drop = False
        replace_idx = None
        for j, (fx, fy, fw, fh) in enumerate(final_boxes):
            ix1 = max(x, fx)
            iy1 = max(y, fy)
            ix2 = min(x + w, fx + fw)
            iy2 = min(y + h, fy + fh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_f = max(1, fw * fh)
            smaller_area = min(area_i, area_f)
            overlap_small = inter / smaller_area
            iou = inter / max(1, area_i + area_f - inter)

            # Drop hanya bila benar-benar duplikat/terkandung kuat.
            # Threshold dibuat lebih longgar agar wajah berdekatan tidak saling menghapus.
            if overlap_small >= contain_threshold and iou < 0.55:
                # Jika kotak baru lebih besar dan melingkupi kotak lama, ganti kotak lama.
                if area_i > area_f and (inter / area_f) >= contain_threshold:
                    replace_idx = j
                    break
                should_drop = True
                break

        if should_drop:
            continue
        if replace_idx is not None:
            final_boxes[replace_idx] = (x, y, w, h)
        else:
            final_boxes.append((x, y, w, h))

    return final_boxes


def detect_faces_dnn(image_rgb: np.ndarray, conf_threshold: float = 0.35) -> list[tuple[int, int, int, int]]:
    """
    Deteksi multi-skala (konsep grid + NMS seperti detektor objek, tanpa YOLO):
    1. Scan gambar utuh (1x1) untuk wajah besar/sedang.
    2. Scan grid tumpang-tindih (2x2, 3x3, opsional 4x4) untuk wajah kecil/ramai.
    3. Gabungkan kandidat kotak dengan NMS + Containment Suppression.
    4. Jika 0 wajah ditemukan, coba rotasi ±25° untuk kepala yang sangat miring.
    """
    if not (DNN_PROTOTXT.exists() and DNN_CAFFEMODEL.exists()):
        return []

    if _DNN_NET_CACHE["net"] is None:
        _DNN_NET_CACHE["net"] = cv2.dnn.readNetFromCaffe(str(DNN_PROTOTXT), str(DNN_CAFFEMODEL))

    net = _DNN_NET_CACHE["net"]
    h, w = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    candidates: list[tuple[int, int, int, int, float]] = []
    # Scale 1: gambar utuh
    full_boxes = _run_dnn_once(net, image_bgr, conf_threshold)
    candidates.extend(full_boxes)

    # Selalu jalankan tiling untuk foto ramai/kecil.
    # (Sebelumnya tiling dilewati saat ada 1 wajah besar; ini bisa melewatkan wajah kecil lain di frame yang sama.)
    tile_conf = max(0.30, conf_threshold)
    candidates.extend(_scan_grid_tiles(net, image_bgr, grid_n=2, overlap=0.35, conf_threshold=tile_conf))
    if min(h, w) >= 220:
        candidates.extend(_scan_grid_tiles(net, image_bgr, grid_n=3, overlap=0.35, conf_threshold=tile_conf))
    if min(h, w) >= 700:
        candidates.extend(_scan_grid_tiles(net, image_bgr, grid_n=4, overlap=0.25, conf_threshold=max(tile_conf, 0.40)))

    # Pass tambahan: upscale untuk wajah kecil (terutama foto ramai resolusi sedang)
    if max(h, w) <= 1600:
        scale = 1.5 if max(h, w) <= 1000 else 1.25
        up = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for bx, by, bw, bh, conf in _run_dnn_once(net, up, conf_threshold):
            candidates.append((int(bx / scale), int(by / scale), int(bw / scale), int(bh / scale), conf))

    merged = _apply_nms(candidates, conf_threshold=conf_threshold, nms_threshold=0.35, contain_threshold=0.80)
    if merged:
        return merged

    # Pass fallback: coba rotasi ±25° untuk kepala yang sangat miring ke kiri/kanan
    center = (w / 2.0, h / 2.0)
    for angle in (-25, 25):
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        inv_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated = cv2.warpAffine(image_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        rot_boxes = _run_dnn_once(net, rotated, conf_threshold)
        for b in rot_boxes:
            candidates.append(_rotate_box_back(b, inv_mat, w, h))

    merged = _apply_nms(candidates, conf_threshold=conf_threshold, nms_threshold=0.35, contain_threshold=0.80)
    if merged:
        return merged

    # Fallback terakhir: turunkan threshold bila benar-benar tidak ada deteksi
    if not full_boxes:
        loose = _run_dnn_once(net, image_bgr, 0.20)
        return _apply_nms(loose, conf_threshold=0.20, nms_threshold=0.35, contain_threshold=0.80)
    return []


def detect_faces_haar(image_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Fallback: deteksi bounding box wajah (x, y, w, h) menggunakan OpenCV Haar Cascade."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def _is_valid_face_shape(w: int, h: int) -> bool:
    """Menyaring kotak dengan rasio terlalu gepeng/memanjang (bukan proporsi wajah/kepala)."""
    if w < 14 or h < 14:
        return False
    ratio = w / float(h)
    return 0.45 <= ratio <= 1.75


def _run_ssdlite_once(
    model: torch.nn.Module,
    image_pil: Image.Image,
    device: torch.device,
    conf_threshold: float,
) -> list[tuple[int, int, int, int, float]]:
    tensor = TF.to_tensor(image_pil).to(device)
    with torch.no_grad():
        pred = model([tensor])[0]

    boxes_out: list[tuple[int, int, int, int, float]] = []
    for box, score in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist()):
        if score < conf_threshold:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        bw, bh = x2 - x1, y2 - y1
        if _is_valid_face_shape(bw, bh):
            boxes_out.append((x1, y1, bw, bh, float(score)))
    return boxes_out


def detect_faces_ssdlite(image_rgb: np.ndarray, conf_threshold: float = 0.45) -> list[tuple[int, int, int, int]]:
    """
    Deteksi kepala/wajah menggunakan SSDLite320 hasil training dataset
    (multi-scale 1x1 + grid 2x2/3x3/4x4 + NMS).
    """
    if not SSDLITE_CKPT.exists():
        return []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _SSDLITE_CACHE["model"] is None:
        det_model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=2, weights_backbone="DEFAULT")
        ckpt = torch.load(SSDLITE_CKPT, map_location=device, weights_only=False)
        det_model.load_state_dict(ckpt["model_state_dict"])
        det_model.to(device)
        det_model.eval()
        _SSDLITE_CACHE["model"] = det_model

    model = _SSDLITE_CACHE["model"]
    pil_full = Image.fromarray(image_rgb)
    w, h = pil_full.size
    candidates = _run_ssdlite_once(model, pil_full, device, conf_threshold)

    tile_conf = max(0.30, conf_threshold - 0.05)
    for grid_n in (2, 3, 4):
        if grid_n >= 4 and min(w, h) < 650:
            continue
        if grid_n >= 3 and min(w, h) < 220:
            continue
        overlap = 0.35 if grid_n <= 3 else 0.25
        tile_w = int(np.ceil(w / (grid_n - overlap * (grid_n - 1))))
        tile_h = int(np.ceil(h / (grid_n - overlap * (grid_n - 1))))
        step_x = max(1, int(tile_w * (1.0 - overlap)))
        step_y = max(1, int(tile_h * (1.0 - overlap)))
        xs = sorted({min(i * step_x, max(0, w - tile_w)) for i in range(grid_n)})
        ys = sorted({min(j * step_y, max(0, h - tile_h)) for j in range(grid_n)})
        for y0 in ys:
            for x0 in xs:
                tile_pil = pil_full.crop((x0, y0, min(w, x0 + tile_w), min(h, y0 + tile_h)))
                for bx, by, bw, bh, sc in _run_ssdlite_once(model, tile_pil, device, tile_conf):
                    candidates.append((x0 + bx, y0 + by, bw, bh, sc))

    # Upscale pass untuk wajah kecil
    if max(w, h) <= 1600:
        scale = 1.5 if max(w, h) <= 1000 else 1.25
        up = pil_full.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
        for bx, by, bw, bh, sc in _run_ssdlite_once(model, up, device, conf_threshold):
            candidates.append((int(bx / scale), int(by / scale), int(bw / scale), int(bh / scale), sc))

    return _apply_nms(candidates, conf_threshold=conf_threshold, nms_threshold=0.35, contain_threshold=0.80)


def detect_faces(image_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Gabungkan deteksi SSDLite320 (hasil training) dan OpenCV DNN SSD lewat NMS
    agar wajah yang terlewat oleh satu detektor tetap tertangkap oleh detektor lain.
    """
    combined: list[tuple[int, int, int, int, float]] = []

    # DNN SSD (umum) - bagus untuk variasi wajah
    if DNN_PROTOTXT.exists() and DNN_CAFFEMODEL.exists():
        for (x, y, w, h) in detect_faces_dnn(image_rgb, conf_threshold=0.35):
            combined.append((x, y, w, h, 0.86))

    # SSDLite (hasil training dataset mask) - bagus untuk domain dataset ini
    if SSDLITE_CKPT.exists():
        for (x, y, w, h) in detect_faces_ssdlite(image_rgb, conf_threshold=0.45):
            combined.append((x, y, w, h, 0.78))

    if combined:
        # contain_threshold lebih longgar agar wajah yang berdekatan tidak saling terhapus
        return _apply_nms(combined, conf_threshold=0.30, nms_threshold=0.35, contain_threshold=0.82)

    # Fallback Haar hanya jika model deteksi utama tidak tersedia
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
