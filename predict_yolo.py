# predict_yolo.py

from ultralytics import YOLO
import os

MODEL_PATH = "yolov8n.pt"


model = YOLO(MODEL_PATH)

def predict_disease(image_path):
    results = model(image_path, verbose=False)[0]

    if len(results.boxes) == 0:
        return "healthy", 95.0, 0.0

    box = results.boxes[0]
    class_id = int(box.cls[0])
    confidence = float(box.conf[0]) * 100
    disease = model.names[class_id]

    # ----------------------------
    # DAMAGE % ESTIMATION
    # ----------------------------
    img_w, img_h = results.orig_shape[1], results.orig_shape[0]
    x1, y1, x2, y2 = box.xyxy[0]
    box_area = (x2 - x1) * (y2 - y1)
    img_area = img_w * img_h
    damage_percent = float((box_area / img_area) * 100)

    return disease, confidence, damage_percent
