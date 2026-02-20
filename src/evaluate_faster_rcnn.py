# ======================================================
# Faster R-CNN Evaluation (COCO mAP@0.5)
# ======================================================

import torch
import numpy as np
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F
from pycocotools.cocoeval import COCOeval

# =========================
# CONFIG
# =========================
IMAGES_DIR = r"D:\AgroGuard-X\data\coco\images\train"
ANNOTATION_FILE = r"D:\AgroGuard-X\data\coco\annotations\train_clean.json"
MODEL_PATH = r"D:\AgroGuard-X\src\models\faster_rcnn.pth"

NUM_CLASSES = 2          # background + 1 class
BATCH_SIZE = 1
NUM_WORKERS = 0

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🔥 Device:", device)

# =========================
# DATASET
# =========================
class CocoEvalDataset(CocoDetection):
    def __getitem__(self, idx):
        image, _ = super().__getitem__(idx)
        image = F.to_tensor(image)

        coco_img_id = self.ids[idx]   # ✅ REAL COCO image_id
        target = {"image_id": torch.tensor([coco_img_id])}

        return image, target



dataset = CocoEvalDataset(IMAGES_DIR, ANNOTATION_FILE)

def collate_fn(batch):
    return tuple(zip(*batch))

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn
)

print("📦 Evaluation images:", len(dataset))

# =========================
# MODEL LOAD
# =========================
model = fasterrcnn_resnet50_fpn(weights=None)

in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features, NUM_CLASSES
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

print("✅ Faster R-CNN model loaded")

# =========================
# INFERENCE + COCO FORMAT
# =========================
coco_gt = dataset.coco
coco_results = []

with torch.no_grad():
    for images, targets in tqdm(loader, desc="🔍 Evaluating", total=len(loader)):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            image_id = int(target["image_id"].item())

            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                coco_results.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2 - x1),
                        float(y2 - y1)
                    ],
                    "score": float(score)
                })

print("📄 Total predictions:", len(coco_results))

# =========================
# COCO EVALUATION
# =========================
if len(coco_results) == 0:
    raise RuntimeError("❌ No predictions generated")

coco_dt = coco_gt.loadRes(coco_results)

coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
coco_eval.params.iouThrs = np.array([0.5])  # mAP@0.5
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

print("🎯 Faster R-CNN Evaluation Completed")
