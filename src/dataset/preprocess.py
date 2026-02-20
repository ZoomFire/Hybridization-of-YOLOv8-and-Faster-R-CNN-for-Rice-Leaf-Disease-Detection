# src/dataset/preprocess.py

import os
import cv2
import shutil

IMG_SIZE = 640

OUT_IMG_DIR = "data/processed/train/images"
OUT_LBL_DIR = "data/processed/train/labels"

os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_LBL_DIR, exist_ok=True)

print("🚀 Preprocessing started...")

# --------- AUTO-DETECT RAW IMAGE DIR ----------
CANDIDATE_IMG_DIRS = [
    "data/raw/train/images",
    "data/raw/train",
    "data/raw/images",
    "data/raw"
]

RAW_IMG_DIR = None
for d in CANDIDATE_IMG_DIRS:
    if os.path.exists(d):
        RAW_IMG_DIR = d
        break

if RAW_IMG_DIR is None:
    raise FileNotFoundError("❌ Could not find raw images directory")

print(f"📂 Using raw images from: {RAW_IMG_DIR}")

# --------- AUTO-DETECT LABEL DIR ----------
CANDIDATE_LBL_DIRS = [
    os.path.join(RAW_IMG_DIR, "labels"),
    "data/raw/train/labels",
    "data/raw/labels",
    RAW_IMG_DIR
]

RAW_LBL_DIR = None
for d in CANDIDATE_LBL_DIRS:
    if os.path.exists(d):
        RAW_LBL_DIR = d
        break

if RAW_LBL_DIR is None:
    raise FileNotFoundError("❌ Could not find raw labels directory")

print(f"📂 Using raw labels from: {RAW_LBL_DIR}")

processed = 0
skipped = 0

for file in os.listdir(RAW_IMG_DIR):

    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(RAW_IMG_DIR, file)
    label_name = os.path.splitext(file)[0] + ".txt"
    label_path = os.path.join(RAW_LBL_DIR, label_name)

    if not os.path.exists(label_path):
        skipped += 1
        continue

    img = cv2.imread(img_path)
    if img is None:
        skipped += 1
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    cv2.imwrite(os.path.join(OUT_IMG_DIR, file), img)
    shutil.copy(label_path, os.path.join(OUT_LBL_DIR, label_name))

    processed += 1

print("\n✅ PREPROCESS COMPLETE")
print(f"✔ Images processed: {processed}")
print(f"⚠ Images skipped : {skipped}")
print("📂 Output → data/processed/train/")
