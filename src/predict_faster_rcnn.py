import torch
import torchvision
import cv2
import os
from torchvision import transforms

# ======================
# CONFIG
# ======================
MODEL_PATH = "output_faster_rcnn/faster_rcnn.pth"
IMAGE_PATH = "ricleaf.jpg"   # tumhara test image
OUTPUT_PATH = "output_faster_rcnn/prediction.jpg"

CLASSES = [
    "background",
    "blast",
    "healthy",
    "insect",
    "leaf_folder",
    "scald",
    "stripes",
    "tungro"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# LOAD MODEL
# ======================
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
    in_features, len(CLASSES)
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ======================
# LOAD IMAGE
# ======================
image = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

transform = transforms.ToTensor()
img_tensor = transform(image_rgb).unsqueeze(0).to(DEVICE)

# ======================
# PREDICTION
# ======================
with torch.no_grad():
    outputs = model(img_tensor)[0]

boxes = outputs["boxes"].cpu().numpy()
scores = outputs["scores"].cpu().numpy()
labels = outputs["labels"].cpu().numpy()

# ======================
# DRAW BOXES
# ======================
for box, score, label in zip(boxes, scores, labels):
    if score < 0.5:
        continue

    x1, y1, x2, y2 = map(int, box)
    class_name = CLASSES[label]

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        image,
        f"{class_name} {score:.2f}",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

os.makedirs("output_faster_rcnn", exist_ok=True)
cv2.imwrite(OUTPUT_PATH, image)

print("✅ Prediction saved at:", OUTPUT_PATH)
