"""
Demo interaktif Deteksi Masker Wajah menggunakan Streamlit.
Mendukung upload foto sendiri maupun memilih langsung sampel dari dataset lokal.
Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import random
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

import config
from evaluate import load_checkpoint
from predict import predict_image

st.set_page_config(page_title="Deteksi Masker Wajah", page_icon="😷", layout="wide")


@st.cache_resource
def get_model(checkpoint_path_str: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, arch, image_size = load_checkpoint(Path(checkpoint_path_str), device)
    return model, classes, arch, image_size, device


def list_images(folder: Path, limit: int = 200) -> list[Path]:
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg"}
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in exts]
    return files[:limit]


def main() -> None:
    st.title("Deteksi Masker Wajah (CNN & Transfer Learning)")
    st.caption("Klasifikasi 3 kategori penggunaan masker: Memakai Masker, Tanpa Masker, dan Masker Tidak Benar.")

    checkpoints = (
        sorted(p for p in config.CHECKPOINTS_DIR.glob("*.pt") if p.name != "face_detector_ssdlite.pt")
        if config.CHECKPOINTS_DIR.exists()
        else []
    )

    with st.sidebar:
        st.header("Pengaturan Model")
        if not checkpoints:
            st.warning(
                "Belum ada checkpoint model di folder `checkpoints/`.\n\n"
                "Latih model terlebih dahulu dengan:\n"
                "```bash\npython train.py --arch mobilenet_v2\n```"
            )
            st.stop()

        selected_ckpt = st.selectbox("Pilih checkpoint model", options=checkpoints, format_func=lambda p: p.name)
        source_mode = st.radio(
            "Sumber Gambar",
            options=[
                "Upload Foto Sendiri",
                "Sampel Dataset Utuh (data/images)",
                "Sampel Data Uji (data/processed/test)",
            ],
        )

        crop_mode_manual = False
        if source_mode == "Upload Foto Sendiri":
            crop_mode_manual = st.checkbox("Mode crop satu wajah (tanpa deteksi wajah)", value=False)

        st.info(
            "Privasi & Lisensi: gambar diproses lokal di memori (tidak disimpan/dikirim keluar). "
            "Model dilatih pada dataset berizin Kaggle (andrewmvd/face-mask-detection, CC0)."
        )

    model, classes, arch, image_size, device = get_model(str(selected_ckpt))
    st.sidebar.success(f"Klasifikasi: `{arch}` pada `{device}`")
    if (config.CHECKPOINTS_DIR / "face_detector_ssdlite.pt").exists():
        st.sidebar.success("Detektor wajah: `SSDLite320` (hasil training)")
    else:
        st.sidebar.caption("Detektor wajah: OpenCV DNN SSD")

    image: Image.Image | None = None
    crop_mode = crop_mode_manual
    ground_truth_label: str | None = None
    source_caption = ""

    if source_mode == "Upload Foto Sendiri":
        uploaded = st.file_uploader("Unggah gambar wajah (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            source_caption = f"File unggahan: `{uploaded.name}`"

    elif source_mode == "Sampel Dataset Utuh (data/images)":
        raw_images = list_images(config.RAW_IMAGES_DIR, limit=300)
        if not raw_images:
            st.warning(f"Tidak ada gambar ditemukan di `{config.RAW_IMAGES_DIR}`.")
            return

        col_sel, col_btn = st.columns([3, 1])
        with col_btn:
            st.write("")
            if st.button("Acak Foto", use_container_width=True):
                st.session_state["raw_img_idx"] = random.randrange(len(raw_images))
        with col_sel:
            default_idx = st.session_state.get("raw_img_idx", 0) % len(raw_images)
            chosen_path = st.selectbox(
                "Pilih foto dari data/images/",
                options=raw_images,
                index=default_idx,
                format_func=lambda p: p.name,
            )

        crop_mode = False
        image = Image.open(chosen_path).convert("RGB")
        source_caption = f"Dataset asli: `{chosen_path.name}`"

    else:
        test_root = config.PROCESSED_DIR / "test"
        if not test_root.exists():
            st.warning(f"Folder `{test_root}` belum ada. Jalankan `python prepare_dataset.py` terlebih dahulu.")
            return

        col_cls, col_file, col_btn = st.columns([1.4, 2, 0.8])
        with col_cls:
            chosen_cls = st.selectbox(
                "Kelas Asli (Ground Truth)",
                options=config.CLASS_NAMES,
                format_func=lambda c: f"{config.CLASS_LABELS_ID.get(c, c)} ({c})",
            )
        cls_images = list_images(test_root / chosen_cls, limit=300)
        if not cls_images:
            st.warning(f"Tidak ada sampel uji di `{test_root / chosen_cls}`.")
            return

        with col_btn:
            st.write("")
            if st.button("Acak Sampel", use_container_width=True):
                st.session_state[f"test_idx_{chosen_cls}"] = random.randrange(len(cls_images))
        with col_file:
            default_idx = st.session_state.get(f"test_idx_{chosen_cls}", 0) % len(cls_images)
            chosen_path = st.selectbox(
                "Pilih sampel wajah uji",
                options=cls_images,
                index=default_idx,
                format_func=lambda p: p.name,
            )

        crop_mode = True
        ground_truth_label = chosen_cls
        image = Image.open(chosen_path).convert("RGB")
        source_caption = f"Data uji terpisah: `{chosen_cls}/{chosen_path.name}`"

    if image is None:
        st.info("Silakan unggah foto atau pilih sampel dari dataset di sidebar.")
        return

    st.caption(source_caption)
    annotated, results = predict_image(image, model, classes, image_size, device, crop_mode=crop_mode)

    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.subheader("Hasil Deteksi")
        st.image(annotated, use_container_width=True)

    with col2:
        st.subheader("Detail Prediksi")
        if ground_truth_label is not None:
            gt_id = config.CLASS_LABELS_ID.get(ground_truth_label, ground_truth_label)
            is_correct = bool(results) and results[0]["label"] == ground_truth_label
            if is_correct:
                st.success(f"Ground Truth: **{gt_id}** — Prediksi BENAR")
            else:
                st.error(f"Ground Truth: **{gt_id}** — Prediksi SALAH")

        for idx, res in enumerate(results, start=1):
            st.markdown(f"**Wajah #{idx}: {res['label_id']}** (`{res['confidence'] * 100:.2f}%`)")
            if "note" in res:
                st.caption(res["note"])
            for cls_name, prob in res["probabilities"].items():
                st.progress(float(prob), text=f"{config.CLASS_LABELS_ID.get(cls_name, cls_name)}: {prob * 100:.2f}%")
            st.divider()


if __name__ == "__main__":
    main()
