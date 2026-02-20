from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from pathlib import Path
import matplotlib.pyplot as plt
import os

# ----------------------------
# AUTO-FIND LATEST best.pt
# ----------------------------
MODEL_DIR = Path("runs/classify")

train_dirs = sorted(
    [d for d in MODEL_DIR.iterdir() if d.is_dir() and d.name.startswith("train")],
    key=lambda x: x.stat().st_mtime,
    reverse=True
)

MODEL_PATH = None
for d in train_dirs:
    candidate = d / "weights" / "best.pt"
    if candidate.exists():
        MODEL_PATH = str(candidate)
        break

if MODEL_PATH is None:
    raise FileNotFoundError("❌ No trained model (best.pt) found in runs/classify")

print(f"✅ Using model: {MODEL_PATH}")

# ----------------------------
# DATASET PATH
# ----------------------------
VAL_DIR = "data/cls/val"

# ----------------------------
# LOAD MODEL
# ----------------------------
model = YOLO(MODEL_PATH)

# ----------------------------
# CLASS NAMES
# ----------------------------
class_names = sorted(os.listdir(VAL_DIR))
class_to_idx = {c: i for i, c in enumerate(class_names)}

# ----------------------------
# PREDICTION STORAGE
# ----------------------------
y_true = []
y_pred = []

print("\n🔍 PREDICTIONS WITH CONFIDENCE:\n")

# ----------------------------
# RUN INFERENCE
# ----------------------------
for cls in class_names:
    cls_dir = os.path.join(VAL_DIR, cls)

    for img in os.listdir(cls_dir):
        img_path = os.path.join(cls_dir, img)

        result = model(img_path, verbose=False)

        probs = result[0].probs
        pred_class = probs.top1
        confidence = probs.top1conf

        y_true.append(class_to_idx[cls])
        y_pred.append(pred_class)

        print(
            f"Image: {img} | "
            f"Actual: {cls} | "
            f"Predicted: {class_names[pred_class]} | "
            f"Confidence: {confidence:.4f}"
        )

# ----------------------------
# METRICS
# ----------------------------
print("\n📊 CLASSIFICATION REPORT (TERMINAL)\n")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\n✅ Accuracy:", accuracy_score(y_true, y_pred))

# ----------------------------
# CONFUSION MATRIX PLOT
# ----------------------------
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Blues",
    values_format="d",
    xticks_rotation=45
)

plt.title("Confusion Matrix - YOLOv8 Classification")
plt.tight_layout()
plt.show()
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

# ----------------------------
# OVERALL METRICS (MACRO & WEIGHTED)
# ----------------------------
print("\n📈 OVERALL METRICS\n")

print("Precision (Macro): ", precision_score(y_true, y_pred, average="macro"))
print("Recall (Macro):    ", recall_score(y_true, y_pred, average="macro"))
print("F1 Score (Macro):  ", f1_score(y_true, y_pred, average="macro"))

print("\nPrecision (Weighted): ", precision_score(y_true, y_pred, average="weighted"))
print("Recall (Weighted):    ", recall_score(y_true, y_pred, average="weighted"))
print("F1 Score (Weighted):  ", f1_score(y_true, y_pred, average="weighted"))
print("\n📊 PER-CLASS METRICS\n")

for i, cls in enumerate(class_names):
    p = precision_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)
    r = recall_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)

    print(f"{cls} → Precision: {p:.4f}, Recall: {r:.4f}, F1-Score: {f1:.4f}")
# terminal_report.py
# AgroGuard-X : Terminal Disease Risk & Advisory Report

from datetime import datetime
import sys

# ----------------------------
# RULE-BASED LOGIC
# ----------------------------
def calculate_severity(confidence, damage):
    if confidence >= 80 or damage >= 30:
        return "High"
    elif confidence >= 50 or damage >= 15:
        return "Medium"
    else:
        return "Low"


def calculate_risk(severity):
    if severity == "High":
        return "High Risk"
    elif severity == "Medium":
        return "Moderate Risk"
    else:
        return "Low Risk"


def generate_advisory(disease, risk):
    if risk == "High Risk":
        return f"{disease} detected. Immediate action required. Apply recommended treatment and consult an agronomist."
    elif risk == "Moderate Risk":
        return f"{disease} detected. Monitor crop closely and consider preventive measures."
    else:
        return f"{disease} detected. Risk level is Low Risk. Monitor crop and consult local agronomist."


# ----------------------------
# MAIN FUNCTION
# ----------------------------
def print_terminal_report(disease, confidence, damage_area):
    severity = calculate_severity(confidence, damage_area)
    risk = calculate_risk(severity)
    advisory = generate_advisory(disease, risk)

    print("\n🌾 AgroGuard-X : Leaf Disease Risk & Advisory System")
    print("-" * 55)
    print(f"{datetime.now()} : Model Inference Completed\n")

    print(f"🐛 Disease Detected : {disease}")
    print(f"📊 Confidence       : {confidence:.2f}%")
    print(f"⚠️  Severity Level  : {severity}")
    print(f"📉 Damage Area     : {damage_area:.2f}%")
    print(f"🚨 Risk Level      : {risk}\n")

    print("🧠 Advisory:")
    print(advisory)
    print("-" * 55)


# ----------------------------
# TERMINAL INPUT
# ----------------------------
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage:")
        print("python terminal_report.py <disease_name> <confidence_%> <damage_%>")
        print("Example:")
        print("python terminal_report.py insect 43.99 5.55")
        sys.exit(1)

    disease_name = sys.argv[1]
    confidence_score = float(sys.argv[2])
    damage_percentage = float(sys.argv[3])

    print_terminal_report(disease_name, confidence_score, damage_percentage)
