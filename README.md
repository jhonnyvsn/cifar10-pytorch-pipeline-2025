# 🖼️ CIFAR-10 End-to-End Classification Pipeline

> A robust, reproducible deep learning workflow for image classification using **PyTorch**.

## 📌 Project Overview
This project implements a complete classification pipeline for the **CIFAR-10** dataset ($32 \times 32$ RGB images, 10 classes). The workflow covers data ingestion, stratified splitting, preprocessing, and training a custom CNN model with rigorous validation strategies to prevent overfitting.

## ⚙️ Configuration & Reproducibility
* **Framework:** Python 3.x + **PyTorch**
* **Reproducibility:** Global random seed set to `2025` (numpy, random, torch).
* **Device:** GPU Acceleration (CUDA) support included.

## 🚀 Execution Pipeline

### 1. Data Loading & Splitting
The dataset is loaded and split into three stratified partitions to preserve class balance:

| Partition | Ratio | Samples | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | 70% | 42,000 | Model learning (with augmentation) |
| **Validation** | 15% | 9,000 | Hyperparameter tuning & Scheduler |
| **Test** | 15% | 9,000 | Final evaluation |

### 2. Preprocessing & Augmentation
* **Normalization:** Standardized using CIFAR-10 mean `(0.4914, 0.4822, 0.4465)` and std `(0.2023, 0.1994, 0.2010)`.
* **Training Augmentation:**
    * `RandomCrop(32, padding=4)`
    * `RandomHorizontalFlip()`
    * `ColorJitter` (brightness, contrast, saturation = 0.2)

### 3. Model Architecture (`SimpleCNN`)
A custom VGG-style CNN designed for efficiency on 32x32 images:

* **Block 1:** 2x `Conv2D` (3→32, 3x3) + BatchNorm + ReLU → `MaxPooling` (2x2)
* **Block 2:** 2x `Conv2D` (32→64, 3x3) + BatchNorm + ReLU → `MaxPooling` (2x2)
* **Classifier Head:**
    * `Dropout(0.3)` → Flatten
    * `Linear` (4096 → 256) + ReLU
    * `Dropout(0.5)`
    * `Linear` (256 → 10)

### 4. Training Strategy
* **Optimizer:** SGD (`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`).
* **Loss Function:** CrossEntropyLoss.
* **Scheduler:** `ReduceLROnPlateau` (monitors validation accuracy).
* **Early Stopping:** Training halts if validation accuracy stops improving for **10 epochs**, automatically saving the best model weights (`best_model_cifar10.pth`).

## 📊 Results & Evaluation
The project generates:
* Training vs. Validation Loss/Accuracy curves.
* Final accuracy reporting on the Test set.
* (Optional) Confusion Matrix and Classification Report.

---

### 👤 Author
Jhonny Vitor Silveira Neves
