import argparse
import os
import subprocess
from pathlib import Path
from risk_advisory import generate_report
from ultralytics import YOLO
from risk_advisory import generate_report

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "data/cls"
IMG_SIZE = 224
EPOCHS = 100

# ----------------------------
# SEVERITY MAPPING
# ----------------------------
def get_severity(confidence: float) -> str:
    if confidence >= 0.85:
        return "Severe"
    elif confidence >= 0.60:
        return "Moderate"
    else:
        return "Mild"


# ----------------------------
# FIND LATEST BEST MODEL
# ----------------------------
def get_latest_model():
    runs_dir = Path("runs/classify")
    if not runs_dir.exists():
        raise FileNotFoundError("❌ runs/classify folder not found")

    train_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("train")],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )

    for d in train_dirs:
        best = d / "weights" / "best.pt"
        if best.exists():
            return str(best)

    raise FileNotFoundError("❌ No trained model (best.pt) found")


# ----------------------------
# TRAIN
# ----------------------------
def train():
    print("🚀 Training YOLOv8 Classification Model...")

    cmd = [
        "yolo",
        "classify", "train",
        "model=yolov8n-cls.pt",
        f"data={DATA_DIR}",
        f"epochs={EPOCHS}",
        f"imgsz={IMG_SIZE}"
    ]

    subprocess.run(cmd, check=True)


# ----------------------------
# EVALUATION / VALIDATION
# ----------------------------
def evaluate():
    model_path = get_latest_model()
    print(f"📊 Evaluating model: {model_path}")

    cmd = [
        "yolo",
        "classify", "val",
        f"model={model_path}",
        f"data={DATA_DIR}"
    ]

    subprocess.run(cmd, check=True)

    print("\n✅ Evaluation complete.")
    print("📂 Check results in: runs/classify/val/")
    print("   - confusion_matrix.png")
    print("   - results.png")


# ----------------------------
# PREDICTION
# ----------------------------
def predict(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ Image not found: {image_path}")

    model_path = get_latest_model()
    print(f"✅ Using model: {model_path}")
    print(f"🔍 Predicting disease for image: {image_path}")

    # ----------------------------
    # LOAD MODEL (Python API)
    # ----------------------------
    model = YOLO(model_path)

    # Run prediction
    results = model(image_path)

    # ----------------------------
    # EXTRACT TOP-1 PREDICTION
    # ----------------------------
    probs = results[0].probs  # classification probs
    top1_idx = probs.top1
    confidence = float(probs.top1conf)

    class_names = results[0].names
    predicted_disease = class_names[top1_idx]

    # ----------------------------
    # DAMAGE AREA (heuristic)
    # ----------------------------
    damage_area = confidence * 12.5  # %

    # ----------------------------
    # RISK & ADVISORY REPORT
    # ----------------------------
    generate_report(
        disease=predicted_disease,
        confidence=confidence,
        damage_area=damage_area
    )
