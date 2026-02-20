# =========================================================
# YOLO STEP-1: TRAINING + GRAPHS (WINDOWS SAFE VERSION)
# =========================================================

from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------------- CONFIG ----------------
DATA_YAML = "data/data.yaml"   # ✅ correct path
MODEL_NAME = "yolov8n.pt"
EPOCHS = 1
IMG_SIZE = 640
BATCH_SIZE = 16
PROJECT_NAME = "runs"
RUN_NAME = "yolo_step1_results_final"

GRAPH_DIR = "paper_graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

# ---------------- MAIN FUNCTION ----------------
def main():

    print("🚀 Loading YOLO model...")
    model = YOLO(MODEL_NAME)

    print("🔥 Starting training...")
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        optimizer="Adam",
        lr0=0.001,
        project=PROJECT_NAME,
        name=RUN_NAME,
        workers=0          # 🔥 IMPORTANT FOR WINDOWS
    )

    print("📊 Loading training logs...")
    results_csv = r"D:\AgroGuard-X\runs\detect\runs\yolo_step1_results_final6\results.csv"

    df = pd.read_csv(results_csv)

    # -------- mAP Curve --------
    plt.figure(figsize=(8,5))
    plt.plot(df["epoch"], df["metrics/mAP50"], label="mAP@0.5")
    plt.plot(df["epoch"], df["metrics/mAP50-95"], label="mAP@0.5:0.95")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title("Mean Average Precision vs Epochs")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{GRAPH_DIR}/mAP_curve.png", dpi=300)
    plt.show()

    # -------- Precision Recall --------
    plt.figure(figsize=(8,5))
    plt.plot(df["epoch"], df["metrics/precision"], label="Precision")
    plt.plot(df["epoch"], df["metrics/recall"], label="Recall")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Precision & Recall Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{GRAPH_DIR}/precision_recall_curve.png", dpi=300)
    plt.show()

    print("✅ Training & graphs completed successfully")

# ---------------- ENTRY POINT ----------------
if __name__ == "__main__":
    main()
