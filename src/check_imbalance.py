from src.utils.class_imbalance import detect_class_imbalance

CLASS_NAMES = [
    "blast",
    "brown_spot",
    "bacterial_blight",
    "tungro",
    "hispa",
    "leaf_folder",
    "healthy"
]

LABEL_DIR = "data/processed/train/labels"

detect_class_imbalance(
    label_dir=LABEL_DIR,
    class_names=CLASS_NAMES,
    threshold=0.5
)
