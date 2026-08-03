# Medical-AI-CBAM

## Breast Ultrasound Image Classification Based on CBAM Attention Mechanism



## Overview

This project focuses on automatic breast ultrasound image classification using deep learning techniques.

Medical ultrasound images usually suffer from complex backgrounds, unclear lesion boundaries, and uneven distribution among different categories. To improve the feature representation ability of convolutional neural networks, this project introduces the **Convolutional Block Attention Module (CBAM)** into the **ResNet18** architecture.

The proposed model enhances the network's ability to capture important channel-wise and spatial features of breast lesions, achieving improved classification performance on the **Breast Ultrasound Images Dataset (BUSI)**.



\---

# Dataset



The experiments are conducted on the public dataset:

**Breast Ultrasound Images Dataset (BUSI)**



The dataset contains three categories:

* Normal
* Benign
* Malignant



Dataset split:

|Dataset|Number of Images|
|-|-|
|Training Set|546|
|Validation/Test Set|117|



\---

# Methodology



The overall pipeline:



```text
BUSI Dataset

        ↓

Image Preprocessing

        ↓

ResNet18 Backbone

        ↓

CBAM Attention Module

        ↓

Classification Head

        ↓

Normal / Benign / Malignant Prediction
```



\---

# Model Architecture



## Baseline Model



A standard **ResNet18** network is used as the baseline classifier.



## Proposed Model



The proposed model integrates CBAM into ResNet18:



```text
Input Image

        ↓

ResNet18 Feature Extraction

        ↓

CBAM Attention Module

        ↓

Global Average Pooling

        ↓

Fully Connected Layer

        ↓

Three-class Classification
```



## CBAM Module



CBAM consists of two sequential attention mechanisms:



### 1\. Channel Attention Module

* Learns the importance of different feature channels.
* Enhances discriminative semantic features.



### 2\. Spatial Attention Module

* Focuses on important lesion regions.
* Suppresses irrelevant background information.



\---

# Improvements



Compared with the original ResNet18, the proposed method introduces:



## 1\. CBAM Attention Mechanism



The attention module enables the model to automatically focus on informative regions and improve lesion feature extraction.



## 2\. Weighted Cross Entropy Loss



A weighted loss function is adopted to reduce the influence of class imbalance among Normal, Benign, and Malignant categories.



## 3\. AdamW Optimization



AdamW optimizer is applied to improve training stability and generalization ability.



## 4\. Early Stopping Strategy



Early stopping is introduced to prevent overfitting during training.



\---

# Experimental Results



## Comparison Experiments



|Model|Accuracy|Macro F1-score|
|-|-|-|
|ResNet18|79%|0.77|
|ResNet18 + Weighted Loss|84%|0.82|
|ResNet18 + CBAM|**89%**|**0.88**|



The experimental results demonstrate that introducing CBAM significantly improves classification performance compared with the baseline ResNet18 model.



\---

# Ablation Study



To analyze the contribution of different components, ablation experiments were conducted:



|Method|Accuracy|
|-|-|
|ResNet18|79%|
|ResNet18 + Weighted Loss|84%|
|ResNet18 + CBAM|89%|



The results indicate that the attention mechanism effectively enhances feature representation capability for ultrasound image classification.



\---

# Confusion Matrix



The confusion matrix of the proposed model:



```text
\[\[17  1  1]
 \[ 6 51  2]
 \[ 0  3 36]]
```



The model achieves relatively strong recognition ability for benign and malignant breast lesions.



\---

# Visualization



Future visualization analysis will include:

* Grad-CAM heatmap visualization
* Attention map visualization
* Feature distribution analysis



\---

# Environment



* Python 3.10
* PyTorch
* Torchvision
* Scikit-learn
* OpenCV



\---

# Installation



Install dependencies:



```bash
pip install -r requirements.txt
```



\---

# Training



Train the model:



```bash
python train.py
```



\---

# Testing



Evaluate the trained model:



```bash
python test.py
```



\---

# Project Structure



```text
Medical-AI-CBAM

│
├── models
│   ├── resnet18.py
│   └── cbam.py
│
├── dataset
│
├── results
│
├── train.py
│
├── test.py
│
├── requirements.txt
│
└── README.md
```



\---

# Future Work



## 1\. Model Interpretability



Applying Grad-CAM and attention visualization methods to improve the interpretability of medical AI models.



## 2\. Advanced Network Architectures



Exploring deeper CNN architectures such as EfficientNet and DenseNet.



## 3\. Transformer-based Medical Imaging Models



Investigating Vision Transformer (ViT) and hybrid CNN-Transformer architectures for medical image analysis.



## 4\. Larger-scale Medical Datasets



Extending experiments to larger clinical datasets for better generalization.



\---

# Author



**Shangquan Fu**

Jiangnan University

Information and Computational Science

