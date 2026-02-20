import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import label_binarize

# -------------------------------------------------
# Setup
# -------------------------------------------------
os.makedirs("results/graphs", exist_ok=True)

CLASSES = [
    "Blast", "Healthy", "Insect",
    "Leaf Folder", "Scald", "Stripes", "Tungro"
]
N_CLASSES = len(CLASSES)

# -------------------------------------------------
# 🔹 INPUT DATA (REPLACE WITH REAL MODEL OUTPUTS)
# -------------------------------------------------

# Ground truth labels
y_true = np.array([
    0,0,0,1,1,1,2,2,2,3,3,4,4,5,6,6
])

# Faster R-CNN prediction probabilities
faster_scores = np.array([
    [0.70,0.10,0.05,0.05,0.03,0.04,0.03],
    [0.75,0.08,0.05,0.04,0.03,0.03,0.02],
    [0.60,0.15,0.10,0.05,0.04,0.04,0.02],
    [0.05,0.80,0.05,0.05,0.02,0.02,0.01],
    [0.04,0.82,0.06,0.04,0.02,0.01,0.01],
    [0.10,0.65,0.10,0.05,0.04,0.03,0.03],
    [0.05,0.05,0.75,0.05,0.04,0.03,0.03],
    [0.05,0.05,0.60,0.15,0.05,0.05,0.05],
    [0.04,0.06,0.70,0.08,0.05,0.04,0.03],
    [0.03,0.03,0.05,0.75,0.07,0.04,0.03],
    [0.02,0.02,0.05,0.78,0.06,0.04,0.03],
    [0.02,0.02,0.03,0.05,0.80,0.04,0.04],
    [0.03,0.03,0.04,0.05,0.70,0.10,0.05],
    [0.02,0.02,0.03,0.04,0.05,0.80,0.04],
    [0.02,0.02,0.03,0.04,0.05,0.04,0.80],
    [0.01,0.01,0.03,0.04,0.05,0.06,0.80]
])

# YOLO prediction probabilities (for comparison)
yolo_scores = faster_scores * 0.9 + 0.02  # example difference

# -------------------------------------------------
# 1️⃣ Class-wise Accuracy (Faster R-CNN)
# -------------------------------------------------
def class_wise_accuracy():
    y_pred = np.argmax(faster_scores, axis=1)
    cm = confusion_matrix(y_true, y_pred)

    print("\n📌 Class-wise Accuracy (Faster R-CNN)\n")
    for i, cls in enumerate(CLASSES):
        acc = cm[i, i] / cm[i].sum()
        print(f"{cls}: {acc:.4f}")

# -------------------------------------------------
# 2️⃣ AUROC (Class-wise + Macro + Micro)
# -------------------------------------------------
def plot_auroc():
    y_true_bin = label_binarize(y_true, classes=range(N_CLASSES))

    plt.figure(figsize=(8, 6))

    aucs = []
    for i in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], faster_scores[:, i])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, label=f"{CLASSES[i]} (AUC={roc_auc:.2f})")

    # Macro AUROC
    macro_auc = np.mean(aucs)

    # Micro AUROC
    fpr_micro, tpr_micro, _ = roc_curve(
        y_true_bin.ravel(), faster_scores.ravel()
    )
    micro_auc = auc(fpr_micro, tpr_micro)

    plt.plot([0,1], [0,1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(
        f"Faster R-CNN AUROC\nMacro={macro_auc:.3f} | Micro={micro_auc:.3f}"
    )
    plt.legend()
    plt.grid(True)

    plt.savefig("results/graphs/faster_rcnn_auroc.png")
    plt.show()

# -------------------------------------------------
# 3️⃣ YOLO vs Faster R-CNN AUROC Comparison
# -------------------------------------------------
def compare_auroc():
    y_true_bin = label_binarize(y_true, classes=range(N_CLASSES))

    fpr_f, tpr_f, _ = roc_curve(
        y_true_bin.ravel(), faster_scores.ravel()
    )
    fpr_y, tpr_y, _ = roc_curve(
        y_true_bin.ravel(), yolo_scores.ravel()
    )

    auc_f = auc(fpr_f, tpr_f)
    auc_y = auc(fpr_y, tpr_y)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_f, tpr_f, label=f"Faster R-CNN (AUC={auc_f:.2f})")
    plt.plot(fpr_y, tpr_y, label=f"YOLO (AUC={auc_y:.2f})")
    plt.plot([0,1], [0,1], "--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("YOLO vs Faster R-CNN AUROC")
    plt.legend()
    plt.grid(True)

    plt.savefig("results/graphs/yolo_vs_faster_auroc.png")
    plt.show()

# -------------------------------------------------
# 4️⃣ Precision–Recall Curves (Best for imbalance)
# -------------------------------------------------
def plot_precision_recall():
    y_true_bin = label_binarize(y_true, classes=range(N_CLASSES))

    plt.figure(figsize=(8, 6))

    for i in range(N_CLASSES):
        precision, recall, _ = precision_recall_curve(
            y_true_bin[:, i], faster_scores[:, i]
        )
        ap = average_precision_score(
            y_true_bin[:, i], faster_scores[:, i]
        )
        plt.plot(recall, precision, label=f"{CLASSES[i]} (AP={ap:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves (Faster R-CNN)")
    plt.legend()
    plt.grid(True)

    plt.savefig("results/graphs/faster_rcnn_pr_curve.png")
    plt.show()

# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":
    class_wise_accuracy()
    plot_auroc()
    compare_auroc()
    plot_precision_recall()
