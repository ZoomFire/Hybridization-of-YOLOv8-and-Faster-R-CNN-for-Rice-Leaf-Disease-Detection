import os
from PIL import Image

ROOT = "data/raw/train"
OUT_IMG = "data/processed/train/images"
OUT_LBL = "data/processed/train/labels"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

classes = sorted(os.listdir(ROOT))
class_map = {cls: i for i, cls in enumerate(classes)}

print("Classes:", class_map)

for cls in classes:
    cls_dir = os.path.join(ROOT, cls)
    if not os.path.isdir(cls_dir):
        continue

    for img_name in os.listdir(cls_dir):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        src = os.path.join(cls_dir, img_name)
        dst = os.path.join(OUT_IMG, f"{cls}_{img_name}")
        os.system(f'copy "{src}" "{dst}"')

        img = Image.open(src)
        w, h = img.size

        # full-image bbox (YOLO format)
        label_path = os.path.join(
            OUT_LBL, f"{cls}_{img_name.rsplit('.',1)[0]}.txt"
        )

        with open(label_path, "w") as f:
            f.write(f"{class_map[cls]} 0.5 0.5 1.0 1.0\n")

print("✅ Classification → YOLO detection labels created")
