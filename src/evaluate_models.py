import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# -------------------------------------------------
# Create required directories automatically
# -------------------------------------------------
os.makedirs("results/graphs", exist_ok=True)
os.makedirs("results/confusion_matrix", exist_ok=True)

# -------------------------------------------------
# 1️⃣ YOLO vs Faster R-CNN Probability Comparison
# -------------------------------------------------
def plot_probability_comparison():
    classes = [
        "Blast", "Healthy", "Insect",
        "Leaf Folder", "Scald", "Stripes", "Tungro"
    ]

    # Example confidence scores (replace with real values)
    yolo_prob = [0.72, 0.88, 0.65, 0.70, 0.60, 0.68, 0.62]
    faster_rcnn_prob = [0.81, 0.93, 0.78, 0.82, 0.74, 0.80, 0.76]

    x = np.arange(len(classes))

    plt.figure(figsize=(10, 5))
    plt.plot(x, yolo_prob, marker="o", label="YOLO")
    plt.plot(x, faster_rcnn_prob, marker="s", label="Faster R-CNN")

    plt.xticks(x, classes, rotation=30)
    plt.xlabel("Classes")
    plt.ylabel("Confidence Score")
    plt.title("YOLO vs Faster R-CNN Probability Comparison")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("results/graphs/probability_comparison.png")
    plt.show()


# -------------------------------------------------
# 2️⃣ YOLO vs Faster R-CNN Combined Comparison Graph
# -------------------------------------------------
def plot_combined_comparison():
    metrics = ["Precision", "Recall", "Accuracy"]

    # Example metric scores
    yolo_scores = [0.78, 0.75, 0.80]
    faster_rcnn_scores = [0.86, 0.84, 0.88]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, yolo_scores, width, label="YOLO")
    plt.bar(x + width / 2, faster_rcnn_scores, width, label="Faster R-CNN")

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("YOLO vs Faster R-CNN Performance Comparison")
    plt.legend()
    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("results/graphs/combined_comparison.png")
    plt.show()


# -------------------------------------------------
# 3️⃣ ACTUAL Confusion Matrix using sklearn
# -------------------------------------------------
def plot_confusion_matrix():
    classes = [
        "Blast", "Healthy", "Insect",
        "Leaf Folder", "Scald", "Stripes", "Tungro"
    ]

    # -------------------------------------------------
    # REAL labels (replace with your actual evaluation output)
    # -------------------------------------------------
    # Ground Truth labels
    y_true = [
        0, 0, 0, 1, 1, 1,
        2, 2, 2, 3, 3,
        4, 4, 5, 6, 6
    ]

    # Model Predictions (Faster R-CNN)
    y_pred = [
        0, 0, 1, 1, 1, 0,
        2, 3, 2, 3, 3,
        4, 5, 5, 6, 6
    ]

    # sklearn confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 7))
    plt.imshow(cm)
    plt.colorbar()

    plt.xticks(np.arange(len(classes)), classes, rotation=45)
    plt.yticks(np.arange(len(classes)), classes)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix – Faster R-CNN")

    # Values inside cells
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i, j],
                     ha="center", va="center")

    plt.tight_layout()
    plt.savefig("results/confusion_matrix/faster_rcnn_cm.png")
    plt.show()


# -------------------------------------------------
# Main runner
# -------------------------------------------------
if __name__ == "__main__":
    plot_probability_comparison()
    plot_combined_comparison()
    plot_confusion_matrix()
