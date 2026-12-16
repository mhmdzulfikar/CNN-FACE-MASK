# Deteksi Masker Wajah Menggunakan CNN dan Transfer Learning

Project praktikum **TIF701 Kecerdasan Buatan** untuk mendeteksi kategori penggunaan masker dari citra wajah (`with_mask`, `without_mask`, `mask_weared_incorrect`) menggunakan PyTorch.

## Apa Itu Transfer Learning & Bagaimana Diterapkan di Project Ini?
**Transfer Learning** adalah teknik menggunakan kembali bobot/pengetahuan dari model CNN yang **sudah pernah dilatih pada dataset raksasa** (seperti **ImageNet**, >1,2 juta gambar dan 1.000 kelas) untuk menyelesaikan tugas baru dengan dataset yang jauh lebih kecil—yaitu klasifikasi masker wajah (3 kelas).

**Cara penerapannya di `models.py`:**
1. **Backbone Pretrained (`MobileNetV2` / `ResNet34`)** — layer awal sudah terlatih mengenali fitur visual dasar (tepi, tekstur kain, bentuk mata, hidung, kontur wajah).
2. **Freezing Layer (`freeze_mode="partial"`)** — layer awal dibekukan (`requires_grad=False`) agar pengetahuan dasarnya terjaga, sementara blok konvolusi terakhir dibuka untuk *fine-tuning*.
3. **Penggantian Classifier Head** — layer klasifikasi terakhir (1.000 kelas ImageNet) diganti dengan `Dropout` + `Linear(..., 3)` untuk memprediksi `mask_weared_incorrect`, `with_mask`, dan `without_mask`.
4. **Baseline Pembanding (`SimpleCNN`)** — CNN sederhana yang dilatih dari nol (tanpa transfer learning) agar performa keduanya bisa dibandingkan secara objektif.

**Kenapa efektif untuk project ini?**
Jumlah data latih relatif terbatas (~2.532 wajah) dan tidak seimbang (`mask_weared_incorrect` hanya ~3%), serta dijalankan di CPU. Dengan transfer learning, model lebih cepat konvergen dan tidak mudah *overfitting* dibanding melatih CNN dari nol.

## Perbaikan Utama dari Notebook Kaggle Awal
Notebook referensi `face-mask-detection-using-pytorch.ipynb` memiliki beberapa bug kritis yang sudah diperbaiki di project ini:
1. **Layer akhir ResNet34 salah diganti** (`model.fc.out_features = last_layer`) → diperbaiki dengan mengganti seluruh `model.fc`.
2. **Pembekuan layer (freezing) salah** (`param.requires_grad = True` hanya membuka bias terakhir) → diperbaiki dengan `freeze_mode` (`head`, `partial`, `none`).
3. **Potensi Data Leakage** (random split per potongan wajah) → diperbaiki dengan **group-level stratified split per gambar asli** (`70% train / 15% val / 15% test`).
4. **Reset `running_loss` di luar `if`**, hanya 1 epoch, dan tanpa evaluasi → diperbaiki dengan training loop lengkap, `AdamW`, `ReduceLROnPlateau`, **class weighting** untuk menangani ketidakseimbangan kelas (`mask_weared_incorrect` ~3%), early/best checkpointing berdasarkan Macro-F1.
5. **Evaluasi & Demo lengkap** → baseline `SimpleCNN` vs Transfer Learning (`ResNet34` & `MobileNetV2`), metrik Accuracy/Precision/Recall/F1, Confusion Matrix, analisis kesalahan, inferensi gambar baru, dan demo Streamlit.

## Struktur Folder
```text
CNN-FACE-MASK/
├── config.py             # Konfigurasi path, kelas, hyperparameter
├── download_dataset.py   # Unduh dataset Kaggle via kagglehub ke folder data/
├── prepare_dataset.py    # Parsing XML Pascal VOC -> crop wajah + split anti-leakage
├── dataset.py            # PyTorch DataLoader, augmentasi pose kepala, class weights
├── models.py             # SimpleCNN (baseline), ResNet34, MobileNetV2
├── train.py              # Training & validasi + simpan checkpoint & kurva
├── evaluate.py           # Evaluasi data testing (metrik, confusion matrix, error analysis)
├── predict.py            # Inferensi gambar (+ deteksi wajah OpenCV DNN SSD & rotasi ±25°)
├── app.py                # Demo web lokal Streamlit (upload foto & pilih sampel dataset)
├── requirements.txt
└── data/                 # Taruh dataset Kaggle di sini (images/ dan annotations/)
```

## 1. Persiapan Dataset
Ekstrak dataset Kaggle **Face Mask Detection** (`andrewmvd/face-mask-detection`) ke folder `data/` sehingga strukturnya:
```text
data/
├── images/
│   ├── maksssksksss0.png
│   └── ...
└── annotations/
    ├── maksssksksss0.xml
    └── ...
```
*(Skrip juga otomatis mendeteksi jika diekstrak satu level lebih dalam, mis. `data/face-mask-detection/images/`.)*

Lalu jalankan preprocessing & split:
```bash
python prepare_dataset.py
```
Output yang dihasilkan:
- `data/processed/{train,val,test}/{kelas}/`
- `data/processed/metadata.csv` & `split_summary.json`
- `outputs/eda_class_distribution.png`

## 2. Training Model
Karena lingkungan lokal berjalan di **CPU**, `mobilenet_v2` adalah pilihan tercepat untuk uji coba pertama, dan `resnet34` / `simple_cnn` untuk perbandingan eksperimen.

**Transfer Learning (ResNet34):**
```bash
python train.py --arch resnet34 --epochs 10 --batch-size 32
```

**Transfer Learning ringan (MobileNetV2 - cepat di CPU):**
```bash
python train.py --arch mobilenet_v2 --epochs 10 --batch-size 32
```

**Baseline CNN (dari nol untuk pembanding):**
```bash
python train.py --arch simple_cnn --epochs 15 --batch-size 32
```

## 3. Evaluasi pada Data Testing
Evaluasi dilakukan terpisah pada split `test` yang tidak pernah dipakai saat training maupun pemilihan model:
```bash
python evaluate.py --checkpoint checkpoints/resnet34_best.pt
```
Output yang dihasilkan di `outputs/`:
- `{arch}_confusion_matrix.png`
- `{arch}_test_metrics.json`
- `{arch}_sample_correct.png`
- `{arch}_sample_errors.png`

## 4. Inferensi Gambar Baru & Demo Streamlit
**CLI:**
```bash
python predict.py --checkpoint checkpoints/resnet34_best.pt --image path/to/foto.jpg
```
*(Tambahkan `--crop-mode` jika gambar sudah berupa potongan satu wajah.)*

**Demo Web Lokal (Streamlit):**
```bash
streamlit run app.py
```
