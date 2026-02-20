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
# CONFIG
# -------------------------------------------------
IOU_THRESHOLD = 0.5
CLASSES = ["Blast", "Healthy", "Insect", "Leaf Folder", "Scald", "Stripes", "Tungro"]
N_CLASSES = len(CLASSES)

os.makedirs("results/graphs", exist_ok=True)

# -------------------------------------------------
# IoU FUNCTION
# -------------------------------------------------
def compute_iou(boxA, boxB):
    """
    box format: [x1, y1, x2, y2]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = boxAArea + boxBArea - interArea
    return interArea / union if union > 0 else 0

# -------------------------------------------------
# SAMPLE INPUT (REPLACE WITH REAL OUTPUTS)
# -------------------------------------------------
# Ground Truth: [box, class]
gt_boxes = [
    ([10,10,50,50], 0),
    ([60,60,100,100], 2),
    ([30,30,70,70], 3)
]

# Predictions: [box, class, confidence]
pred_boxes = [
    ([12,12,48,48], 0, 0.90),
    ([62,62,98,98], 2, 0.85),
    ([30,30,70,70], 1, 0.40)  # wrong class
]

# -------------------------------------------------
# IoU-BASED MATCHING
# -------------------------------------------------
def match_detections(gt_boxes, pred_boxes):
    y_true = []
    y_pred = []
    y_score = []

    used_preds = set()

    for gt_box, gt_cls in gt_boxes:
        best_iou = 0
        best_pred = None
        best_idx = -1

        for i, (p_box, p_cls, p_score) in enumerate(pred_boxes):
            if i in used_preds:
                continue

            iou = compute_iou(gt_box, p_box)
            if iou > best_iou:
                best_iou = iou
                best_pred = (p_cls, p_score)
                best_idx = i

        if best_iou >= IOU_THRESHOLD:
            used_preds.add(best_idx)
            y_true.append(gt_cls)
            y_pred.append(best_pred[0])
            y_score.append(best_pred[1])
        else:
            # False Negative
            y_true.append(gt_cls)
            y_pred.append(-1)
            y_score.append(0.0)

    return np.array(y_true), np.array(y_pred), np.array(y_score)

# -------------------------------------------------
# METRIC PIPELINE
# -------------------------------------------------
y_true, y_pred, y_score = match_detections(gt_boxes, pred_boxes)

# Remove unmatched (-1)
valid = y_pred != -1
y_true = y_true[valid]
y_pred = y_pred[valid]
y_score = y_score[valid]

# -------------------------------------------------
# 1️⃣ CLASS-WISE ACCURACY
# -------------------------------------------------
def class_wise_accuracy():
    cm = confusion_matrix(y_true, y_pred, labels=range(N_CLASSES))
    print("\n📌 Class-wise Accuracy\n")
    for i, cls in enumerate(CLASSES):
        total = cm[i].sum()
        acc = cm[i, i] / total if total > 0 else 0
        print(f"{cls}: {acc:.3f}")

# -------------------------------------------------
# 2️⃣ AUROC (MACRO + MICRO)
# -------------------------------------------------
def plot_auroc():
    y_true_bin = label_binarize(y_true, classes=range(N_CLASSES))

    scores = np.zeros((len(y_score), N_CLASSES))
    for i, cls in enumerate(y_pred):
        scores[i, cls] = y_score[i]

    plt.figure(figsize=(8,6))
    aucs = []

    for i in range(N_CLASSES):
        if y_true_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], scores[:, i])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, label=f"{CLASSES[i]} (AUC={roc_auc:.2f})")

    macro_auc = np.mean(aucs)

    fpr_micro, tpr_micro, _ = roc_curve(
        y_true_bin.ravel(), scores.ravel()
    )
    micro_auc = auc(fpr_micro, tpr_micro)

    plt.plot([0,1], [0,1], "--")
    plt.title(f"Faster R-CNN AUROC\nMacro={macro_auc:.2f} | Micro={micro_auc:.2f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)

    plt.savefig("results/graphs/faster_rcnn_iou_auroc.png")
    plt.show()

# -------------------------------------------------
# 3️⃣ PRECISION–RECALL CURVE
# -------------------------------------------------
def plot_pr_curve():
    y_true_bin = label_binarize(y_true, classes=range(N_CLASSES))

    scores = np.zeros((len(y_score), N_CLASSES))
    for i, cls in enumerate(y_pred):
        scores[i, cls] = y_score[i]

    plt.figure(figsize=(8,6))

    for i in range(N_CLASSES):
        if y_true_bin[:, i].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(y_true_bin[:, i], scores[:, i])
        ap = average_precision_score(y_true_bin[:, i], scores[:, i])
        plt.plot(r, p, label=f"{CLASSES[i]} (AP={ap:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve (IoU-based Matching)")
    plt.legend()
    plt.grid(True)

    plt.savefig("results/graphs/faster_rcnn_iou_pr.png")
    plt.show()

# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":
    class_wise_accuracy()
    plot_auroc()
    plot_pr_curve()
