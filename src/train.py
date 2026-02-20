# src/train.py

from ultralytics import YOLO
from config import DATA_YAML, MODEL_NAME, EPOCHS, IMG_SIZE, BATCH_SIZE

def train_model():
    print("🚀 Training with class imbalance handling...")

    model = YOLO(MODEL_NAME)

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project="runs/detect",
        name="rice_disease_yolo",
        cls=1.5,          # 🔥 class loss weight ↑
        box=7.5,
        patience=15,
        augment=True      # 🔥 auto augmentation
    )

    print("✅ Training completed!")

if __name__ == "__main__":
    train_model()
