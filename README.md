# 🌾 Hybrid Rice Leaf Disease Detection using YOLOv8 and Faster R-CNN

A hybrid deep learning framework for **rice leaf disease detection** that combines the real-time object detection capability of **YOLOv8** with the high localization accuracy of **Faster R-CNN**. The project performs disease localization and classification on rice leaf images to support early diagnosis and precision agriculture.

---

# 📌 Project Overview

Rice is one of the world's most important food crops, and timely detection of leaf diseases is essential for improving crop yield and reducing agricultural losses.

This project develops a **hybrid disease detection pipeline** by leveraging the complementary strengths of two state-of-the-art object detection models:

* **YOLOv8** for fast and efficient disease detection.
* **Faster R-CNN** for accurate localization and classification.

The framework compares both models using standard object detection metrics and demonstrates their effectiveness in detecting multiple rice leaf diseases.

---

# 🚀 Features

* 🌿 Automated rice leaf disease detection
* 🎯 Disease localization using bounding boxes
* ⚡ Real-time inference with YOLOv8
* 🎯 High-precision detection using Faster R-CNN
* 📊 Performance comparison between both models
* 📈 Precision, Recall, F1-Score and mAP evaluation
* 🔄 End-to-end deep learning pipeline
* 📦 Modular implementation for easy experimentation

---

# 🛠 Tech Stack

* Python
* PyTorch
* Ultralytics YOLOv8
* Faster R-CNN (Torchvision)
* OpenCV
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

# 📂 Dataset

The dataset consists of annotated rice leaf images containing multiple disease categories with bounding-box annotations.

### Sample Disease Classes

* Bacterial Leaf Blight
* Brown Spot
* Leaf Blast
* Leaf Smut
* Tungro
* Healthy Leaf
* Other Disease Categories

*(The model can be trained on any YOLO-format annotated rice leaf dataset.)*

---

# ⚙️ Methodology

## 1. Data Preprocessing

* Image resizing
* Image normalization
* Data augmentation
* Bounding-box validation
* Dataset splitting (Train / Validation / Test)

---

## 2. YOLOv8 Detection

YOLOv8 performs one-stage object detection by simultaneously predicting

* Bounding boxes
* Disease class
* Confidence score

Advantages

* Real-time inference
* Lightweight architecture
* Fast training
* Efficient deployment

---

## 3. Faster R-CNN Detection

Faster R-CNN performs two-stage object detection

Stage 1

* Region Proposal Network (RPN)

Stage 2

* Classification
* Bounding-box refinement

Advantages

* Better localization
* Higher detection precision
* Robust performance on challenging images

---

## 4. Hybrid Framework

The hybrid pipeline combines

* YOLOv8 for rapid disease detection
* Faster R-CNN for refined localization and validation

This approach balances inference speed with detection accuracy, making it suitable for smart agriculture applications.

---

# 📊 Model Performance

## YOLOv8 Classification Metrics

| Class | Precision |    Recall |  F1-Score | Support |
| ----- | --------: | --------: | --------: | ------: |
| 0     |     0.728 |     0.880 |     0.800 |     635 |
| 1     | **0.896** |     0.757 | **0.821** |     822 |
| 2     |     0.779 | **0.880** | **0.830** |     313 |
| 3     |     0.785 |     0.801 |     0.793 |     282 |
| 4     |     0.250 |     0.548 |     0.358 |      31 |
| 5     |     0.730 |     0.706 |     0.720 |     327 |
| 6     |     0.807 |     0.635 |     0.711 |     389 |

---

## Average Classification Performance

| Metric           | Precision |    Recall |  F1-Score |
| ---------------- | --------: | --------: | --------: |
| Macro Average    |     0.713 |     0.746 |     0.719 |
| Weighted Average | **0.795** | **0.781** | **0.780** |

---

## Faster R-CNN Evaluation

### Mean Average Precision (mAP)

| Metric    |      Value |
| --------- | ---------: |
| mAP@0.50  | **0.6611** |
| Recall    |  **1.000** |
| Precision | **0.9254** |

---

# 📈 Evaluation Metrics

The project evaluates detection performance using

* Precision
* Recall
* F1-Score
* Mean Average Precision (mAP@0.50)
* Weighted Average Metrics
* Macro Average Metrics

These metrics provide a comprehensive assessment of disease detection accuracy and localization quality.

---

# 📂 Project Structure

```text
Hybrid-Rice-Leaf-Disease-Detection/
│
├── dataset/
│   ├── images/
│   ├── labels/
│
├── models/
│   ├── yolov8/
│   ├── faster_rcnn/
│
├── notebooks/
│   └── Training.ipynb
│
├── outputs/
│   ├── predictions/
│   ├── metrics/
│   ├── confusion_matrix/
│
├── src/
│   ├── preprocessing.py
│   ├── train_yolov8.py
│   ├── train_faster_rcnn.py
│   ├── inference.py
│   ├── evaluation.py
│   └── visualization.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Hybrid-Rice-Leaf-Disease-Detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Train YOLOv8

```bash
python train_yolov8.py
```

Train Faster R-CNN

```bash
python train_faster_rcnn.py
```

Run inference

```bash
python inference.py
```

---

# 📊 Results

* Developed a hybrid deep learning framework combining **YOLOv8** and **Faster R-CNN** for rice leaf disease detection.
* Achieved a **weighted Precision of 0.795**, **Recall of 0.781**, and **F1-score of 0.780** using YOLOv8 classification.
* Faster R-CNN obtained a **Precision of 0.9254**, **Recall of 1.000**, and **mAP@0.50 of 0.6611**, demonstrating robust object localization performance.
* The hybrid framework effectively balances **real-time inference** with **high localization accuracy**, making it suitable for intelligent crop disease monitoring.

---

# 🌱 Applications

* Smart Agriculture
* Precision Farming
* Automated Crop Monitoring
* Disease Surveillance
* Mobile-based Disease Diagnosis
* Agricultural Decision Support Systems

---

# 🔮 Future Work

* Integration of Vision Transformers (ViT)
* Real-time drone-based disease detection
* Deployment using TensorRT for edge devices
* Mobile application using ONNX/TFLite
* Explainable AI (Grad-CAM) for disease visualization
* Multi-crop disease detection framework

---

# 👨‍💻 Author

**Siddhant Awasthi**

**M.Tech – Data Science & Engineering**

**Machine Learning | Computer Vision | Deep Learning | Precision Agriculture | Explainable AI**

---

