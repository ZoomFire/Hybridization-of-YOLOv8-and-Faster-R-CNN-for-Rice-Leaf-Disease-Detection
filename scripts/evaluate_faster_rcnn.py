import torch
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as F
from torchvision.ops import box_iou
from torch.utils.data import DataLoader

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 2   # SAME AS TRAINING (background + 1 class)
iou_threshold = 0.5

# 🔥 CORRECTED PATHS
images_path = "data/coco/images/train"
annotation_file = "data/coco/annotations/train.json"

print("Using device:", DEVICE)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = fasterrcnn_resnet50_fpn(weights=None)

in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

model.load_state_dict(torch.load("faster_rcnn.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

print("Model loaded successfully!\n")

# -------------------------------------------------
# LOAD COCO DATASET
# -------------------------------------------------
def collate_fn(batch):
    return tuple(zip(*batch))

dataset = CocoDetection(
    root=images_path,
    annFile=annotation_file
)

data_loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=collate_fn
)

print("COCO dataset loaded!\n")

# -------------------------------------------------
# EVALUATION LOOP
# -------------------------------------------------
TP, FP, FN = 0, 0, 0

with torch.no_grad():
    for images, targets in tqdm(data_loader):

        images = [F.to_tensor(img).to(DEVICE) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):

            pred_boxes = output["boxes"].cpu()

            true_boxes = []
            for obj in target:
                bbox = obj["bbox"]
                x1 = bbox[0]
                y1 = bbox[1]
                x2 = bbox[0] + bbox[2]
                y2 = bbox[1] + bbox[3]
                true_boxes.append([x1, y1, x2, y2])

            if len(true_boxes) == 0:
                FP += len(pred_boxes)
                continue

            true_boxes = torch.tensor(true_boxes, dtype=torch.float32)

            if len(pred_boxes) == 0:
                FN += len(true_boxes)
                continue

            ious = box_iou(pred_boxes, true_boxes)
            max_iou, _ = ious.max(dim=1)

            matched = (max_iou >= iou_threshold).sum().item()

            TP += matched
            FP += (max_iou < iou_threshold).sum().item()
            FN += max(0, len(true_boxes) - matched)

# -------------------------------------------------
# METRICS
# -------------------------------------------------
precision = TP / (TP + FP + 1e-6)
recall = TP / (TP + FN + 1e-6)
f1 = 2 * precision * recall / (precision + recall + 1e-6)

print("\n==============================")
print(" Faster R-CNN Evaluation Results")
print("==============================")
print(f"True Positives : {TP}")
print(f"False Positives: {FP}")
print(f"False Negatives: {FN}")
print("------------------------------")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("==============================\n")
