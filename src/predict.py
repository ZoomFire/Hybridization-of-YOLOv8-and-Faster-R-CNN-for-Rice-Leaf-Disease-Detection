# src/predict.py

from ultralytics import YOLO
import cv2

from utils.severity import calculate_severity, severity_level
from utils.recommendation import get_recommendation
from utils.explainability import generate_attention_map

def predict_image(image_path):
    model = YOLO("runs/detect/rice_disease_yolo/weights/best.pt")

    img = cv2.imread(image_path)
    h, w, _ = img.shape

    results = model(image_path)
    boxes_for_heatmap = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            disease = model.names[cls_id]

            severity = calculate_severity(
                box.xywhn[0].tolist(), w, h
            )
            level = severity_level(severity)
            treatment = get_recommendation(disease, level)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes_for_heatmap.append([x1, y1, x2, y2])

            print("🦠 Disease :", disease)
            print("🔥 Severity:", severity, "%")
            print("⚠ Level   :", level)
            print("💊 Treatment:", treatment)
            print("-" * 40)

    explained_img = generate_attention_map(img, boxes_for_heatmap)
    cv2.imshow("Model Attention Map", explained_img)
    cv2.waitKey(0)

if __name__ == "__main__":
    predict_image("test.jpg")
