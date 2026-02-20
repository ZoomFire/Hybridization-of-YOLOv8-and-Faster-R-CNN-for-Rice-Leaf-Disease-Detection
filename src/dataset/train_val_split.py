# src/dataset/train_val_split.py

import os
import random
import shutil

TRAIN_IMG_DIR = "data/processed/train/images"
TRAIN_LBL_DIR = "data/processed/train/labels"

VAL_IMG_DIR = "data/processed/val/images"
VAL_LBL_DIR = "data/processed/val/labels"

os.makedirs(VAL_IMG_DIR, exist_ok=True)
os.makedirs(VAL_LBL_DIR, exist_ok=True)

images = [f for f in os.listdir(TRAIN_IMG_DIR)
          if f.lower().endswith((".jpg", ".jpeg", ".png"))]

if len(images) == 0:
    raise RuntimeError("❌ No images found in processed train folder")

random.shuffle(images)

split_idx = int(0.8 * len(images))
val_images = images[split_idx:]

for img in val_images:
    lbl = os.path.splitext(img)[0] + ".txt"

    src_img = os.path.join(TRAIN_IMG_DIR, img)
    src_lbl = os.path.join(TRAIN_LBL_DIR, lbl)

    dst_img = os.path.join(VAL_IMG_DIR, img)
    dst_lbl = os.path.join(VAL_LBL_DIR, lbl)

    if not os.path.exists(src_lbl):
        print(f"⚠ Label missing for {img}, skipping")
        continue

    shutil.move(src_img, dst_img)
    shutil.move(src_lbl, dst_lbl)

print(f"✅ Train–Val split done | Validation images: {len(val_images)}")
