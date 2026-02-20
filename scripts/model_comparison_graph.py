import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------------
# ENTER YOUR ACTUAL RESULTS HERE
# (Replace these with your real values)
# -------------------------------------------------

yolo_ap50 = 0.91
yolo_ap75 = 0.88
yolo_map  = 0.90

rcnn_ap50 = 0.94
rcnn_ap75 = 0.92
rcnn_map  = 0.93

hybrid_ap50 = 0.96
hybrid_ap75 = 0.94
hybrid_map  = 0.95

# -------------------------------------------------
# Prepare Data
# -------------------------------------------------

models = ["YOLO", "Faster R-CNN", "Hybrid"]

ap50 = [yolo_ap50, rcnn_ap50, hybrid_ap50]
ap75 = [yolo_ap75, rcnn_ap75, hybrid_ap75]
map_all = [yolo_map, rcnn_map, hybrid_map]

x = np.arange(len(models))
width = 0.25

# -------------------------------------------------
# Plot Graph
# -------------------------------------------------

plt.figure()

plt.bar(x - width, ap50, width, label="AP@0.5")
plt.bar(x, ap75, width, label="AP@0.75")
plt.bar(x + width, map_all, width, label="mAP@0.5:0.95")

plt.xticks(x, models)
plt.ylabel("Score")
plt.title("Model Comparison - YOLO vs Faster R-CNN vs Hybrid")
plt.legend()

plt.savefig("model_comparison_graph.png")
plt.close()

print("Graph saved as model_comparison_graph.png")
