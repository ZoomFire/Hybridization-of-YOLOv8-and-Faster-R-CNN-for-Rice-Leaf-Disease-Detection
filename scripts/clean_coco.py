import os
import json

# ===== PATHS =====
IMAGES_DIR = r"D:\AgroGuard-X\data\coco\images\train"

INPUT_JSON = r"D:\AgroGuard-X\data\coco\annotations\train.json"
OUTPUT_JSON = r"D:\AgroGuard-X\data\coco\annotations\train_clean.json"

# ===== LOAD JSON =====
with open(INPUT_JSON, "r") as f:
    coco = json.load(f)

print("Original images:", len(coco["images"]))
print("Original annotations:", len(coco["annotations"]))

# ===== FILTER IMAGES =====
valid_images = []
valid_image_ids = set()

for img in coco["images"]:
    img_path = os.path.join(IMAGES_DIR, img["file_name"])
    if os.path.exists(img_path):
        valid_images.append(img)
        valid_image_ids.add(img["id"])

# ===== FILTER ANNOTATIONS =====
valid_annotations = [
    ann for ann in coco["annotations"]
    if ann["image_id"] in valid_image_ids
]

# ===== SAVE CLEAN JSON =====
clean_coco = {
    "images": valid_images,
    "annotations": valid_annotations,
    "categories": coco["categories"]
}

with open(OUTPUT_JSON, "w") as f:
    json.dump(clean_coco, f)

print("\n✅ CLEAN DATASET CREATED")
print("Valid images:", len(valid_images))
print("Valid annotations:", len(valid_annotations))
print("Saved to:", OUTPUT_JSON)
