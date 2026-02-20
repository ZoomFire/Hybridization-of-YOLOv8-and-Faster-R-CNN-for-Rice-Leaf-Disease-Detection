# =========================================================
# STEP-2: CLASS BALANCING + AUGMENTATION (FIXED VERSION)
# =========================================================

import cv2
import random
from pathlib import Path

# -------- CONFIG --------
IMG_DIR = Path("data/processed/train/images")
LBL_DIR = Path("data/processed/train/labels")
AUG_MULTIPLIER = 3   # number of augmented copies per image

# -------- AUGMENTATION FUNCTIONS --------
def augment_image(img):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)  # horizontal flip
    if random.random() > 0.5:
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=20)  # brightness
    if random.random() > 0.5:
        h, w = img.shape[:2]
        angle = random.randint(-15, 15)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h))
    return img

# -------- MAIN FUNCTION --------
def main():
    images = list(IMG_DIR.glob("*.jpg"))
    print(f"Found {len(images)} training images")

    for img_path in images:
        label_path = LBL_DIR / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        label_text = label_path.read_text()

        for i in range(AUG_MULTIPLIER):
            aug_img = augment_image(img)

            new_img_name = f"{img_path.stem}_aug{i}.jpg"
            new_lbl_name = f"{img_path.stem}_aug{i}.txt"

            cv2.imwrite(str(IMG_DIR / new_img_name), aug_img)
            (LBL_DIR / new_lbl_name).write_text(label_text)

    print("✅ Augmentation completed successfully")

# -------- ENTRY POINT --------
if __name__ == "__main__":
    main()
