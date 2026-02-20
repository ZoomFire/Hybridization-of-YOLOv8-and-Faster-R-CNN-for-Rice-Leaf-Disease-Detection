import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.metrics import confusion_matrix, precision_recall_curve

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 2

images_path = "data/coco/images/train"
annotation_file = "data/coco/annotations/train.json"

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
model.load_state_dict(torch.load("faster_rcnn.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
def collate_fn(batch):
    return tuple(zip(*batch))

dataset = CocoDetection(root=images_path, annFile=annotation_file)
loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# -------------------------------------------------
# STORE RESULTS
# -------------------------------------------------
results = []
all_true = []
all_scores = []

with torch.no_grad():
    for images, targets in tqdm(loader):

        images = [F.to_tensor(img).to(DEVICE) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):

            image_id = target[0]["image_id"]

            boxes = output["boxes"].cpu()
            scores = output["scores"].cpu()
            labels = output["labels"].cpu()

            gt_labels = [obj["category_id"] for obj in target]

            for box, score, label in zip(boxes, scores, labels):

                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1

                results.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(width), float(height)],
                    "score": float(score)
                })

                all_scores.append(score.item())
                all_true.append(1 if int(label) in gt_labels else 0)

# -------------------------------------------------
# SAVE PREDICTIONS
# -------------------------------------------------
with open("coco_predictions.json", "w") as f:
    json.dump(results, f)

# -------------------------------------------------
# COCO EVALUATION
# -------------------------------------------------
coco_gt = COCO(annotation_file)
coco_dt = coco_gt.loadRes("coco_predictions.json")

coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# -------------------------------------------------
# CLASS-WISE AP
# -------------------------------------------------
print("\nClass-wise AP:")
for i, catId in enumerate(coco_gt.getCatIds()):
    coco_eval.params.catIds = [catId]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------
threshold = 0.5
pred_binary = [1 if s >= threshold else 0 for s in all_scores]

cm = confusion_matrix(all_true, pred_binary)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix - Faster R-CNN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

# -------------------------------------------------
# PR CURVE
# -------------------------------------------------
precision, recall, _ = precision_recall_curve(all_true, all_scores)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Faster R-CNN")
plt.savefig("pr_curve.png")
plt.close()

print("\nGraphs saved:")
print("confusion_matrix.png")
print("pr_curve.png")
