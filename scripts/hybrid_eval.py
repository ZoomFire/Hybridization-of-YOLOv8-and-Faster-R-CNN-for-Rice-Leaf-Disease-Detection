import torch
import json
import numpy as np
from tqdm import tqdm
from torchvision.ops import nms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

images_path = "data/coco/images/train"
annotation_file = "data/coco/annotations/train.json"

num_classes = 2
alpha = 0.6  # YOLO weight
beta = 0.4   # Faster R-CNN weight

# -------------------------------------------------
# LOAD FASTER R-CNN
# -------------------------------------------------
rcnn = fasterrcnn_resnet50_fpn(weights=None)
in_features = rcnn.roi_heads.box_predictor.cls_score.in_features
rcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
rcnn.load_state_dict(torch.load("faster_rcnn.pth", map_location=DEVICE))
rcnn.to(DEVICE)
rcnn.eval()

# -------------------------------------------------
# LOAD YOLO
# -------------------------------------------------
yolo = YOLO("yolo26n.pt")  # use your trained YOLO model

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------
def collate_fn(batch):
    return tuple(zip(*batch))

dataset = CocoDetection(root=images_path, annFile=annotation_file)
loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

results = []

# -------------------------------------------------
# HYBRID EVALUATION LOOP
# -------------------------------------------------
with torch.no_grad():
    for images, targets in tqdm(loader):

        img = images[0]
        image_id = targets[0][0]["image_id"]

        img_tensor = F.to_tensor(img).to(DEVICE)

        # Faster R-CNN predictions
        rcnn_out = rcnn([img_tensor])[0]
        r_boxes = rcnn_out["boxes"].cpu()
        r_scores = rcnn_out["scores"].cpu()
        r_labels = rcnn_out["labels"].cpu()

        # YOLO predictions
        yolo_out = yolo(img)
        y_boxes = []
        y_scores = []
        y_labels = []

        for box in yolo_out[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            y_boxes.append([x1.item(), y1.item(), x2.item(), y2.item()])
            y_scores.append(box.conf.item())
            y_labels.append(int(box.cls.item()) + 1)

        y_boxes = torch.tensor(y_boxes)
        y_scores = torch.tensor(y_scores)
        y_labels = torch.tensor(y_labels)

        # Combine predictions
        all_boxes = torch.cat([r_boxes, y_boxes], dim=0)
        all_scores = torch.cat([beta * r_scores, alpha * y_scores], dim=0)
        all_labels = torch.cat([r_labels, y_labels], dim=0)

        # Apply NMS
        keep = nms(all_boxes, all_scores, 0.5)

        final_boxes = all_boxes[keep]
        final_scores = all_scores[keep]
        final_labels = all_labels[keep]

        # Convert to COCO format
        for box, score, label in zip(final_boxes, final_scores, final_labels):

            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1

            results.append({
                "image_id": image_id,
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(score)
            })

# -------------------------------------------------
# SAVE PREDICTIONS
# -------------------------------------------------
with open("hybrid_predictions.json", "w") as f:
    json.dump(results, f)

print("Hybrid predictions saved!")

# -------------------------------------------------
# COCO EVALUATION
# -------------------------------------------------
coco_gt = COCO(annotation_file)
coco_dt = coco_gt.loadRes("hybrid_predictions.json")

coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()
