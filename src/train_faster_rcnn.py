# ======================================================
# Faster R-CNN Training (Windows + GPU Safe)
# ======================================================

import os
import torch
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import functional as F

# =========================
# CONFIG
# =========================
IMAGES_DIR = r"D:\AgroGuard-X\data\coco\images\train"
ANNOTATION_FILE = r"D:\AgroGuard-X\data\coco\annotations\train_clean.json"

NUM_CLASSES = 2          # background + 1 class
BATCH_SIZE = 1           # GPU safe (RTX 3050 4GB)
NUM_WORKERS = 0          # VERY IMPORTANT for Windows
NUM_EPOCHS = 100
DEBUG_SIZE = 50          # small dataset for fast debug

MODEL_SAVE_PATH = "src/models/faster_rcnn.pth"

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🔥 Device:", device)

# =========================
# DATASET
# =========================
class CocoTrainDataset(CocoDetection):
    def __getitem__(self, idx):
        image, anns = super().__getitem__(idx)
        image = F.to_tensor(image)

        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def train():
    # =========================
    # LOAD DATASET
    # =========================
    dataset = CocoTrainDataset(IMAGES_DIR, ANNOTATION_FILE)
    print("📦 Full dataset size (raw):", len(dataset))

    # 🔥 Debug subset (avoid long waits)
    dataset = Subset(dataset, range(DEBUG_SIZE))
    print("🧪 Debug dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    # =========================
    # MODEL
    # =========================
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, NUM_CLASSES
    )

    model.to(device)

    # =========================
    # OPTIMIZER
    # =========================
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)

    # =========================
    # TRAINING LOOP
    # =========================
    print("\n🚀 Training started...\n")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for images, targets in loop:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            loss_value = losses.item()
            epoch_loss += loss_value

            loop.set_postfix(loss=loss_value)

        print(f"✅ Epoch {epoch+1} completed | Avg Loss: {epoch_loss/len(loader):.4f}")

    # =========================
    # SAVE MODEL
    # =========================
    os.makedirs("src/models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print(f"\n✅ Model saved at {MODEL_SAVE_PATH}")
    print("🎉 Training Finished Successfully!")


# =========================
# MAIN (Windows SAFE)
# =========================
if __name__ == "__main__":
    train()
