from ultralytics import YOLO
from sklearn.metrics import classification_report
import os

MODEL_PATH = "runs/classify/train/weights/best.pt"
VAL_DIR = "data/cls/val"

model = YOLO(MODEL_PATH)

y_true = []
y_pred = []

class_names = sorted(os.listdir(VAL_DIR))
class_to_idx = {c: i for i, c in enumerate(class_names)}

for cls in class_names:
    img_dir = os.path.join(VAL_DIR, cls)
    for img in os.listdir(img_dir):
        img_path = os.path.join(img_dir, img)
        result = model(img_path)

        pred_idx = result[0].probs.top1
        y_pred.append(pred_idx)
        y_true.append(class_to_idx[cls])

print("\n📄 Classification Report (Terminal)\n")
print(classification_report(y_true, y_pred, target_names=class_names))
