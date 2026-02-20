import json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# -------------------------------------------------
# PATHS
# -------------------------------------------------
annotation_file = "data/coco/annotations/train.json"

yolo_pred_file = "yolo_predictions.json"
rcnn_pred_file = "coco_predictions.json"
hybrid_pred_file = "hybrid_predictions.json"

# -------------------------------------------------
# FUNCTION TO COMPUTE COCO METRICS
# -------------------------------------------------
def evaluate_model(pred_file):

    coco_gt = COCO(annotation_file)
    coco_dt = coco_gt.loadRes(pred_file)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # Extract key metrics
    stats = coco_eval.stats

    ap50 = stats[1]     # AP@0.5
    ap75 = stats[2]     # AP@0.75
    map_all = stats[0]  # mAP@0.5:0.95
    recall = stats[8]   # AR@100

    return ap50, ap75, map_all, recall


# -------------------------------------------------
# EVALUATE ALL MODELS
# -------------------------------------------------
print("\nEvaluating YOLO...")
yolo_ap50, yolo_ap75, yolo_map, yolo_recall = evaluate_model(yolo_pred_file)

print("\nEvaluating Faster R-CNN...")
rcnn_ap50, rcnn_ap75, rcnn_map, rcnn_recall = evaluate_model(rcnn_pred_file)

print("\nEvaluating Hybrid...")
hybrid_ap50, hybrid_ap75, hybrid_map, hybrid_recall = evaluate_model(hybrid_pred_file)

# -------------------------------------------------
# PRINT COMPARISON TABLE
# -------------------------------------------------
print("\n🔥  Performance Comparison (Auto Generated)")
print("=" * 90)

print(f"{'Metric':<15}{'YOLO':<20}{'Faster R-CNN':<25}{'Hybrid':<20}")
print("-" * 90)

print(f"{'AP@0.5':<15}{yolo_ap50:<20.4f}{rcnn_ap50:<25.4f}{hybrid_ap50:<20.4f}")
print(f"{'AP@0.75':<15}{yolo_ap75:<20.4f}{rcnn_ap75:<25.4f}{hybrid_ap75:<20.4f}")
print(f"{'mAP':<15}{yolo_map:<20.4f}{rcnn_map:<25.4f}{hybrid_map:<20.4f}")
print(f"{'Recall':<15}{yolo_recall:<20.4f}{rcnn_recall:<25.4f}{hybrid_recall:<20.4f}")

print("=" * 90)
