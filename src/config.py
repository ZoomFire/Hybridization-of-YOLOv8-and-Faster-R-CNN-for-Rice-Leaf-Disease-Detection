# src/config.py

# Paths
DATA_YAML = "data/data.yaml"
MODEL_NAME = "yolov8n.pt"   # nano model (fast & lightweight)
SAVE_DIR = "runs/detect"

# Training params
EPOCHS = 100
IMG_SIZE = 640
BATCH_SIZE = 16
LEARNING_RATE = 0.001

# Prediction
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
