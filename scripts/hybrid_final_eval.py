import os
import json
from tqdm import tqdm
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ==============================
# PATHS (EDIT IF NEEDED)
# ==============================
MODEL_PATH = "runs/detect/train/weights/best.pt"
ANNOTATION_PATH = "annotations/instances_val.json"
VAL_IMAGE_FOLDER = "val/images"

# ==============================
# LOAD MODEL & COCO GT
# ==============================
model = YOLO(MODEL_PATH)
coco_gt = COCO(ANNOTATION_PATH)

image_ids = coco_gt.getImgIds()
categories = coco_gt.loadCats(coco_gt.getCatIds())

# Create mapping from YOLO class index → COCO category_id
coco_category_ids = [cat["id"] for cat in categories]

print("COCO Categories:", coco_category_ids)

results = []

print("\nGenerating YOLO COCO predictions...")

for image_id in tqdm(image_ids):

    img_info = coco_gt.loadImgs(image_id)[0]
    img_path = os.path.join(VAL_IMAGE_FOLDER, img_info["file_name"])

    if not os.path.exists(img_path):
        print(f"Image not found: {img_path}")
        continue

    predictions = model(img_path, conf=0.001)

    for pred in predictions:
        if pred.boxes is None:
            continue

        boxes = pred.boxes.xyxy.cpu().numpy()
        scores = pred.boxes.conf.cpu().numpy()
        classes = pred.boxes.cls.cpu().numpy()

        for box, score, cls in zip(boxes, scores, classes):
            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1

            # 🔥 SAFE CATEGORY MAPPING
            coco_category_id = coco_category_ids[int(cls)]

            results.append({
                "image_id": int(image_id),
                "category_id": int(coco_category_id),
                "bbox": [
                    float(x1),
                    float(y1),
                    float(width),
                    float(height)
                ],
                "score": float(score)
            })

print("Total YOLO Predictions:", len(results))

# ==============================
# SAVE PREDICTIONS
# ==============================
with open("yolo_predictions.json", "w") as f:
    json.dump(results, f)

print("✅ YOLO predictions saved!")

# ==============================
# COCO EVALUATION
# ==============================
print("\nEvaluating YOLO...")

coco_dt = coco_gt.loadRes("yolo_predictions.json")
coco_eval = COCOeval(coco_gt, coco_dt, "bbox")

coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

yolo_stats = coco_eval.stats
