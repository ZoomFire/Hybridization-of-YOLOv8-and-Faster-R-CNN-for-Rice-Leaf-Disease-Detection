import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as F
from torchvision.ops import box_iou
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, precision_recall_curve

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 2
iou_threshold = 0.5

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

all_scores = []
all_true = []
all_ious = []

# -------------------------------------------------
# EVALUATION LOOP
# -------------------------------------------------
with torch.no_grad():
    for images, targets in tqdm(loader):

        img = images[0]
        img_tensor = F.to_tensor(img).to(DEVICE)
        outputs = model([img_tensor])[0]

        pred_boxes = outputs["boxes"].cpu()
        pred_scores = outputs["scores"].cpu()

        true_boxes = []
        for obj in targets[0]:
            bbox = obj["bbox"]
            x1 = bbox[0]
            y1 = bbox[1]
            x2 = bbox[0] + bbox[2]
            y2 = bbox[1] + bbox[3]
            true_boxes.append([x1, y1, x2, y2])

        if len(true_boxes) == 0 or len(pred_boxes) == 0:
            continue

        true_boxes = torch.tensor(true_boxes, dtype=torch.float32)
        ious = box_iou(pred_boxes, true_boxes)

        max_iou, _ = ious.max(dim=1)

        all_scores.extend(pred_scores.numpy())
        all_true.extend((max_iou >= iou_threshold).int().numpy())
        all_ious.extend(max_iou.numpy())

# -------------------------------------------------
# 1️⃣ Precision–Recall Curve
# -------------------------------------------------
precision, recall, thresholds = precision_recall_curve(all_true, all_scores)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (Faster R-CNN)")
plt.savefig("faster_rcnn_pr_curve.png")
plt.close()

# -------------------------------------------------
# 2️⃣ F1 Score Curve
# -------------------------------------------------
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-6)

plt.figure()
plt.plot(thresholds, f1_scores[:-1])
plt.xlabel("Confidence Threshold")
plt.ylabel("F1 Score")
plt.title("F1 Score vs Confidence (Faster R-CNN)")
plt.savefig("faster_rcnn_f1_curve.png")
plt.close()

# -------------------------------------------------
# 3️⃣ Confusion Matrix
# -------------------------------------------------
pred_binary = [1 if s >= 0.5 else 0 for s in all_scores]
cm = confusion_matrix(all_true, pred_binary)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix (Faster R-CNN)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("faster_rcnn_confusion_matrix.png")
plt.close()

# -------------------------------------------------
# 4️⃣ IoU Distribution
# -------------------------------------------------
plt.figure()
plt.hist(all_ious, bins=30)
plt.xlabel("IoU")
plt.ylabel("Frequency")
plt.title("IoU Distribution (Faster R-CNN)")
plt.savefig("faster_rcnn_iou_distribution.png")
plt.close()

# -------------------------------------------------
# 5️⃣ Confidence Distribution
# -------------------------------------------------
plt.figure()
plt.hist(all_scores, bins=30)
plt.xlabel("Confidence Score")
plt.ylabel("Frequency")
plt.title("Confidence Distribution (Faster R-CNN)")
plt.savefig("faster_rcnn_confidence_distribution.png")
plt.close()

print("\nGraphs Generated:")
print("faster_rcnn_pr_curve.png")
print("faster_rcnn_f1_curve.png")
print("faster_rcnn_confusion_matrix.png")
print("faster_rcnn_iou_distribution.png")
print("faster_rcnn_confidence_distribution.png")
