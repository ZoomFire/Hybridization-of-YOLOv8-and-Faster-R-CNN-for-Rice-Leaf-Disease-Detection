# =========================================================
# REAL CLASS-WISE AUROC FROM YOLOv8 (AUTO MODEL DETECTION)
# =========================================================

from ultralytics import YOLO
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
import json
import os
from pathlib import Path

# ================= CONFIG =================
DATA_YAML = "data/data.yaml"

CLASS_NAMES = [
    "blast",
    "brown_spot",
    "bacterial_blight",
    "tungro",
    "hispa",
    "leaf_folder",
    "healthy"
]

NUM_CLASSES = len(CLASS_NAMES)

# ================= FIND MODEL AUTOMATICALLY =================
pt_files = list(Path("runs").rglob("*.pt"))

assert len(pt_files) > 0, "❌ No .pt model file found anywhere in runs/"

# Prefer best.pt, else last.pt
best_models = [p for p in pt_files if p.name == "best.pt"]
model_path = best_models[0] if best_models else pt_files[0]

print(f"✅ Using model: {model_path}")

# ================= LOAD MODEL =================
model = YOLO(str(model_path))

# ================= RUN VALIDATION =================
print("🧪 Running validation (saving predictions)...")
results = model.val(
    data=DATA_YAML,
    split="val",
    conf=0.001,
    iou=0.5,
    save_json=True,
    plots=False,
    workers=0
)

# ================= FIND PREDICTIONS.JSON =================
json_files = list(Path("runs").rglob("predictions.json"))
assert len(json_files) > 0, "❌ predictions.json not found"

pred_path = json_files[-1]  # use latest
print(f"📥 Using predictions file: {pred_path}")

with open(pred_path, "r") as f:
    preds = json.load(f)

# ================= EXTRACT SCORES =================
y_true, y_scores = [], []

for item in preds:
    for gt, scores in zip(item["gt_classes"], item["pred_scores"]):
        y_true.append(gt)
        y_scores.append(scores)

y_true = np.array(y_true)
y_scores = np.array(y_scores)

# ================= AUROC =================
y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

auroc_results = {}
for i, cls in enumerate(CLASS_NAMES):
    auroc_results[cls] = round(
        roc_auc_score(y_true_bin[:, i], y_scores[:, i]), 3
    )

auroc_results["Macro Average"] = round(
    np.mean(list(auroc_results.values())), 3
)

# ================= SAVE =================
df = pd.DataFrame.from_dict(auroc_results, orient="index", columns=["AUROC"])
df.to_csv("classwise_auroc.csv")

print("\n✅ CLASS-WISE AUROC RESULTS")
print(df)
print("\n📁 Saved as classwise_auroc.csv")
