# src/dataset/apply_super_resolution.py

import sys
import os
import shutil

sys.path.append(os.path.abspath("src"))

from utils.super_resolution import upscale_image


# Input / Output paths
IMAGE_DIR = "data/processed/train/images"
LABEL_DIR = "data/processed/train/labels"

# We will REPLACE rare class images with SR versions
TEMP_DIR = "data/processed/train/images_sr"

# Rare disease keywords (match dataset naming)
RARE_KEYWORDS = ["tungro", "hispa"]

os.makedirs(TEMP_DIR, exist_ok=True)

print("🚀 Applying Super-Resolution on rare classes...")

for img_name in os.listdir(IMAGE_DIR):
    if not img_name.lower().endswith((".jpg", ".png")):
        continue

    if any(k in img_name.lower() for k in RARE_KEYWORDS):
        img_path = os.path.join(IMAGE_DIR, img_name)
        sr_img_path = os.path.join(TEMP_DIR, img_name)

        upscale_image(img_path, sr_img_path)

        # 🔁 Replace original image with SR image
        shutil.copy(sr_img_path, img_path)

print("✅ Super-Resolution applied ONLY on rare classes")
