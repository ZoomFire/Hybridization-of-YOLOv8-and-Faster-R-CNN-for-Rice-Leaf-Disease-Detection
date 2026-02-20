# =========================================================
# AUROC CALCULATION FOR YOLO MULTI-CLASS
# =========================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# Example ground truth & predictions
y_true = np.array([0,1,2,3,4,5,6])
y_scores = np.random.rand(len(y_true), 7)

classes = list(range(7))
y_true_bin = label_binarize(y_true, classes=classes)

plt.figure(figsize=(8,6))

for i in range(7):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multi-Class AUROC Curve")
plt.legend()
plt.grid(True)
plt.show()
