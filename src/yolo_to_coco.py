import os
import json
import shutil
from PIL import Image

YOLO_IMG_DIR = "data/processed/train/images"
YOLO_LBL_DIR = "data/processed/train/labels"

COCO_IMG_DIR = "data/coco/images/train"
COCO_ANN_FILE = "data/coco/annotations/train.json"

os.makedirs(COCO_IMG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(COCO_ANN_FILE), exist_ok=True)

classes = ["blast", "healthy", "insect", "leaf_folder", "scald", "stripes", "tungro"]
categories = [{"id": i+1, "name": cls} for i, cls in enumerate(classes)]

coco = {
    "images": [],
    "annotations": [],
    "categories": categories
}

ann_id = 1
img_id = 1

image_files = os.listdir(YOLO_IMG_DIR)
print("🖼️ YOLO images found:", len(image_files))

for img_name in image_files:
    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(YOLO_IMG_DIR, img_name)
    lbl_path = os.path.join(YOLO_LBL_DIR, img_name.rsplit(".", 1)[0] + ".txt")

    shutil.copy(img_path, os.path.join(COCO_IMG_DIR, img_name))

    img = Image.open(img_path)
    w, h = img.size

    coco["images"].append({
        "id": img_id,
        "file_name": img_name,
        "width": w,
        "height": h
    })

    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.split())
                x = (xc - bw/2) * w
                y = (yc - bh/2) * h
                bw *= w
                bh *= h

                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls) + 1,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0
                })
                ann_id += 1

    img_id += 1

with open(COCO_ANN_FILE, "w") as f:
    json.dump(coco, f, indent=4)

print("✅ COCO conversion done")
print("Images:", len(coco["images"]))
print("Annotations:", len(coco["annotations"]))
