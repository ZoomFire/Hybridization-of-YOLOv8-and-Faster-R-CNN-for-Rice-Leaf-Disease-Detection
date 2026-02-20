import os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

annotation_file = "data/coco/annotations/train.json"

rcnn_pred_file = "coco_predictions.json"
hybrid_pred_file = "hybrid_predictions.json"


def evaluate_model(pred_file):

    if not os.path.exists(pred_file):
        print(f"\n⚠ File not found: {pred_file}")
        return None

    coco_gt = COCO(annotation_file)
    coco_dt = coco_gt.loadRes(pred_file)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return coco_eval.stats


print("\nEvaluating Faster R-CNN...")
rcnn_stats = evaluate_model(rcnn_pred_file)

print("\nEvaluating Hybrid...")
hybrid_stats = evaluate_model(hybrid_pred_file)

print("\n🔥  RCNN vs Hybrid Comparison")
print("=" * 80)

print(f"{'Metric':<15}{'Faster R-CNN':<25}{'Hybrid':<25}")
print("-" * 80)

print(f"{'AP@0.5':<15}{rcnn_stats[1]:<25.4f}{hybrid_stats[1]:<25.4f}")
print(f"{'AP@0.75':<15}{rcnn_stats[2]:<25.4f}{hybrid_stats[2]:<25.4f}")
print(f"{'mAP':<15}{rcnn_stats[0]:<25.4f}{hybrid_stats[0]:<25.4f}")
print(f"{'Recall':<15}{rcnn_stats[8]:<25.4f}{hybrid_stats[8]:<25.4f}")

print("=" * 80)
