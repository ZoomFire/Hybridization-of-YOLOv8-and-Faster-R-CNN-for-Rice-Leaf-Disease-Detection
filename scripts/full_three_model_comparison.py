import os
import json
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# -------------------------------------------------
# SETTINGS (MATCH TRAIN WITH TRAIN)
# -------------------------------------------------
annotation_file = "data/coco/annotations/train.json"
images_folder = "data/coco/images/train"
yolo_model_path = "yolo26n.pt"

resize_size = 640

# -------------------------------------------------
# LOAD COCO GT
# -------------------------------------------------
coco_gt = COCO(annotation_file)

# -------------------------------------------------
# STEP 1: GENERATE YOLO COCO PREDICTIONS
# -------------------------------------------------
print("\nGenerating YOLO COCO predictions...")

yolo = YOLO(yolo_model_path)
results = []

image_ids = coco_gt.getImgIds()

for img_id in tqdm(image_ids):

    img_info = coco_gt.loadImgs(img_id)[0]
    img_path = os.path.join(images_folder, img_info["file_name"])

    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.resize(img, (resize_size, resize_size))

    yolo_out = yolo(img, verbose=False)

    if len(yolo_out[0].boxes) == 0:
        continue

    for box in yolo_out[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        width = x2 - x1
        height = y2 - y1

        results.append({
            "image_id": img_id,
            "category_id": int(box.cls.item()) + 1,
            "bbox": [float(x1), float(y1), float(width), float(height)],
            "score": float(box.conf.item())
        })

# Save YOLO predictions
if len(results) == 0:
    print("\n❌ No YOLO predictions generated. Check dataset paths.")
else:
    with open("yolo_predictions.json", "w") as f:
        json.dump(results, f)
    print("✅ YOLO predictions saved!")

# -------------------------------------------------
# SAFE EVALUATION FUNCTION
# -------------------------------------------------
def evaluate_model(pred_file):

    if not os.path.exists(pred_file):
        print(f"\n⚠ {pred_file} not found.")
        return None

    with open(pred_file, "r") as f:
        data = json.load(f)

    if len(data) == 0:
        print(f"\n⚠ {pred_file} is empty.")
        return None

    coco_dt = coco_gt.loadRes(pred_file)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return coco_eval.stats


# -------------------------------------------------
# STEP 2: EVALUATE ALL MODELS
# -------------------------------------------------
print("\nEvaluating YOLO...")
yolo_stats = evaluate_model("yolo_predictions.json")

print("\nEvaluating Faster R-CNN...")
rcnn_stats = evaluate_model("coco_predictions.json")

print("\nEvaluating Hybrid...")
hybrid_stats = evaluate_model("hybrid_predictions.json")

# -------------------------------------------------
# STEP 3: PRINT COMPARISON TABLE
# -------------------------------------------------
# ================================
# FINAL COMPARISON SUMMARY
# ================================

print("\n==============================")
print("FINAL MODEL COMPARISON")
print("==============================")

# Safe check instead of direct array truth checking
if (
    yolo_stats is not None and len(yolo_stats) > 0 and
    rcnn_stats is not None and len(rcnn_stats) > 0 and
    hybrid_stats is not None and len(hybrid_stats) > 0
):

    print(f"\nYOLO AP (0.50:0.95): {yolo_stats[0]:.4f}")
    print(f"Faster R-CNN AP (0.50:0.95): {rcnn_stats[0]:.4f}")
    print(f"Hybrid AP (0.50:0.95): {hybrid_stats[0]:.4f}")

    print("\n------------------------------")

    print(f"YOLO AP@0.50: {yolo_stats[1]:.4f}")
    print(f"Faster R-CNN AP@0.50: {rcnn_stats[1]:.4f}")
    print(f"Hybrid AP@0.50: {hybrid_stats[1]:.4f}")

    print("\n------------------------------")

    print(f"YOLO Recall: {yolo_stats[8]:.4f}")
    print(f"Faster R-CNN Recall: {rcnn_stats[8]:.4f}")
    print(f"Hybrid Recall: {hybrid_stats[8]:.4f}")

    print("\n==============================")

    # Best model detection
    ap_scores = {
        "YOLO": yolo_stats[0],
        "Faster R-CNN": rcnn_stats[0],
        "Hybrid": hybrid_stats[0]
    }

    best_model = max(ap_scores, key=ap_scores.get)
    print(f"\n🏆 Best Model based on AP (0.50:0.95): {best_model}")

else:
    print("❌ Error: One or more model stats are missing.")
