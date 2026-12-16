from pathlib import Path

# Direktori utama project
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_IMAGES_DIR = DATA_DIR / "images"
RAW_ANNOTATIONS_DIR = DATA_DIR / "annotations"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Kelas target (urut konsisten dengan ImageFolder: alfabetis)
# Catatan: ImageFolder mengurutkan folder secara alfabetis!
CLASS_NAMES = ["mask_weared_incorrect", "with_mask", "without_mask"]
CLASS_LABELS_ID = {
    "mask_weared_incorrect": "Masker Tidak Benar",
    "with_mask": "Memakai Masker",
    "without_mask": "Tanpa Masker",
}
NUM_CLASSES = len(CLASS_NAMES)

# Warna anotasi (RGB untuk Matplotlib/PIL, BGR untuk OpenCV)
CLASS_COLORS_RGB = {
    "with_mask": (34, 197, 94),             # hijau
    "without_mask": (239, 68, 68),          # merah
    "mask_weared_incorrect": (245, 158, 11), # kuning/oranye
}

# Reproducibility
SEED = 42

# Rasio pembagian dataset (per GAMBAR ASLI untuk mencegah data leakage)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Preprocessing & normalisasi ImageNet (standar untuk Transfer Learning)
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Hyperparameter default
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
