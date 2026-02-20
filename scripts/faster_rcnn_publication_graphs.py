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
from sklearn.metrics import precision_recall_curve

# ----------------------------
# SETTINGS
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 2
iou_threshold = 0.5

images_path = "data/coco/images/train"
annotation_file = "data/coco/annotations/train.json"

plt.style.use("seaborn-v0_8-paper")

# ----------------------------
# LOAD MODEL
# ----------------------------
model = fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
model.load_state_dict(torch.load("faster_rcnn.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ----------------------------
# LOAD DATA
# ----------------------------
def collate_fn(batch):
    return tuple(zip(*batch))

dataset = CocoDetection(root=images_path, annFile=annotation_file)
loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

all_scores = []
all_true = []
all_ious = []
class_scores = {1: []}
class_true = {1: []}

# ----------------------------
# EVALUATION LOOP
# ----------------------------
with torch.no_grad():
    for images, targets in tqdm(loader):

        img = images[0]
        img_tensor = F.to_tensor(img).to(DEVICE)
        outputs = model([img_tensor])[0]

        pred_boxes = outputs["boxes"].cpu()
        pred_scores = outputs["scores"].cpu()
        pred_labels = outputs["labels"].cpu()

        true_boxes = []
        true_labels = []

        for obj in targets[0]:
            bbox = obj["bbox"]
            x1 = bbox[0]
            y1 = bbox[1]
            x2 = bbox[0] + bbox[2]
            y2 = bbox[1] + bbox[3]
            true_boxes.append([x1, y1, x2, y2])
            true_labels.append(obj["category_id"])

        if len(true_boxes) == 0 or len(pred_boxes) == 0:
            continue

        true_boxes = torch.tensor(true_boxes, dtype=torch.float32)
        ious = box_iou(pred_boxes, true_boxes)

        max_iou, indices = ious.max(dim=1)

        for score, iou, pred_label, idx in zip(pred_scores, max_iou, pred_labels, indices):

            match = 1 if iou >= iou_threshold else 0

            all_scores.append(score.item())
            all_true.append(match)
            all_ious.append(iou.item())

            if pred_label.item() in class_scores:
                class_scores[pred_label.item()].append(score.item())
                class_true[pred_label.item()].append(match)

# ----------------------------
# CREATE FIGURE
# ----------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# (A) Overall PR Curve
precision, recall, _ = precision_recall_curve(all_true, all_scores)
axes[0, 0].plot(recall, precision)
axes[0, 0].set_title("(A) Overall Precision-Recall Curve")
axes[0, 0].set_xlabel("Recall")
axes[0, 0].set_ylabel("Precision")

# (B) Class-wise PR Curve
for cls in class_scores:
    p, r, _ = precision_recall_curve(class_true[cls], class_scores[cls])
    axes[0, 1].plot(r, p, label=f"Class {cls}")

axes[0, 1].set_title("(B) Class-wise PR Curves")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].legend()

# (C) IoU Distribution
axes[1, 0].hist(all_ious, bins=30)
axes[1, 0].set_title("(C) IoU Distribution")
axes[1, 0].set_xlabel("IoU")
axes[1, 0].set_ylabel("Frequency")

# (D) Confidence Distribution
axes[1, 1].hist(all_scores, bins=30)
axes[1, 1].set_title("(D) Confidence Score Distribution")
axes[1, 1].set_xlabel("Confidence")
axes[1, 1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("faster_rcnn_publication_figure.png", dpi=300)
plt.close()

print("\nPublication-style figure saved:")
print("faster_rcnn_publication_figure.png")
