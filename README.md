# Solar Cell Defect Detection (ELPV Dataset)

This repository contains the code and experiments for a machine learning project focused on detecting defects in solar cells using the ELPV dataset. The project explores attention mechanisms to improve classification performance.

## Project Overview

The primary goal of this project is to classify solar cell electroluminescence images as either defective or defect-free. The project includes two main approaches: a baseline architecture and an enhanced architecture incorporating a Convolutional Block Attention Module (CBAM).

## Repository Structure

* `denseNet.ipynb`: The baseline model implementation.
* `enchanced-CBAM.ipynb`: The improved model implementation featuring CBAM.

## Model Architectures & Improvements

### 1. Baseline Model (`denseNet.ipynb`)
The baseline approach utilizes a pre-trained **DenseNet-169** architecture for feature extraction. The extracted features are then reshaped and passed through a custom **Self-Attention** layer before final classification using Dense layers with Dropout.

**Baseline Results (ELPV Test Set):**
* **Accuracy:** 89.24%
* **Macro Precision:** 0.9027
* **Macro Recall:** 0.8584
* **Macro F1-Score:** 0.8757
* **AUC-ROC:** 0.9435

### 2. Enhanced Model (`enchanced-CBAM.ipynb`)
To improve the network's ability to focus on critical defect regions, the architecture was upgraded into a hybrid framework. The key improvement is the integration of a **Convolutional Block Attention Module (CBAM)** directly after the DenseNet-169 feature extractor, before the Global Average Pooling and Self-Attention layers. The CBAM block applies both Channel and Spatial attention, refining the feature maps and suppressing irrelevant background noise.

**Enhanced Results (ELPV Test Set):**
* **Accuracy:** 91.48%
* **Macro Precision:** 0.9467
* **Macro Recall:** 0.8750
* **Macro F1-Score:** 0.9004
* **AUC-ROC:** 0.9319

### The Improvement
By adding the CBAM block, the model achieved a notable increase in its primary metrics:
* **Accuracy** increased by **+2.24%** (from 89.24% to 91.48%).
* **Macro F1-Score** improved by **+0.0247** (from 0.8757 to 0.9004).
* **Macro Precision** saw a significant jump of **+0.0440**, indicating a reduction in false positives when identifying defects.

While the AUC-ROC saw a marginal dip (from 0.9435 to 0.9319), the overall classification performance (Accuracy and F1-Score) is tangibly better, demonstrating the effectiveness of combining CBAM with Self-Attention for this computer vision task.

## Technologies Used
* TensorFlow / Keras
* Python 3
* Pandas, NumPy, Scikit-learn, Matplotlib

---

**Author:** Manit Singh
