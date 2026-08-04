# Medical-AI-CBAM

## Breast Ultrasound Image Classification Based on CBAM Attention Mechanism



## Overview

Breast ultrasound imaging is one of the most widely used techniques for breast cancer diagnosis due to its safety and low cost. However, ultrasound images usually contain significant speckle noise, blurred lesion boundaries, and complex backgrounds, making automatic classification challenging.

In this project, a deep learning framework based on **ResNet18** is proposed for breast ultrasound image classification. To improve feature extraction capability, **the Convolutional Block Attention Module (CBAM)** is incorporated into the backbone network. Furthermore, weighted cross-entropy loss, data augmentation, AdamW optimization, and early stopping strategies are adopted to improve model robustness and alleviate class imbalance. Experimental results on the BUSI dataset demonstrate that the proposed approach achieves superior classification performance compared with the baseline model.



\---

# Dataset



The experiments are conducted on the public dataset:

**Breast Ultrasound Images Dataset (BUSI)**



The dataset contains three categories:

* Normal
* Benign
* Malignant



Dataset Split



The dataset is randomly divided into training and testing sets.

|Dataset|Images|
|-|-|
|Training Set|546|
|Testing Set|117|
|Total|663|

The original BUSI dataset contains 780 ultrasound images.
During preprocessing, duplicated and low-quality samples were removed,
resulting in 663 images used in our experiments.

\---

# Methodology



The overall pipeline:



```text
BUSI Dataset

        ↓

Data Preprocessing

        ↓

Data Augmentation

        ↓

ResNet18 Backbone

        ↓

CBAM Attention Module

        ↓

Classifier

        ↓

Weighted Cross Entropy Loss

        ↓

AdamW Optimizer

        ↓

Early Stopping

        ↓

Grad-CAM Visualization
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

CBAM is inserted between the second and third residual stages of the ResNet18 backbone (i.e., after layer2 and before layer3), enhancing intermediate feature representations prior to deeper semantic abstraction and final classification.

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



|Model|Accuracy|Precision|Recall|Macro F1-score|
|-|-|-|-|-|
|ResNet18|79%|0.77|0.81|0.77|
|ResNet18 + Weighted Loss|84%|0.82|0.83|0.82|
|ResNet18 + CBAM|**90%**|**0.89**|**0.88**|**0.88**|



All results are evaluated on the independent testing set.



\---

# Ablation Study



To investigate the effectiveness of each component, ablation experiments were conducted.



|Model|Accuracy|Macro F1-score|
|-|-|-|
|ResNet18|79%|0.77|
|ResNet18 + Weighted Loss|84%|0.82|
|ResNet18 + CBAM|87%|0.85|
|ResNet18 + Weighted Loss + CBAM|**90%**|**0.88**|



The results indicate that the attention mechanism effectively enhances feature representation capability for ultrasound image classification.



\---

# Confusion Matrix



The confusion matrix of the proposed model:



The confusion matrix is shown below:



![Confusion Matrix](results/confusion_matrix.png)



The model achieves relatively strong recognition ability for benign and malignant breast lesions.



\---

# Visualization



## Grad-CAM



Grad-CAM is used to visualize the regions that contribute most to the prediction.

The visualization results demonstrate that the CBAM model focuses more on lesion-related areas.



![GradCAM](results/gradcam/benign.jpg)



\---

## Training Curve



### Accuracy

![Accuracy](results/training_accuracy.png)



### Loss

![Loss](results/training_loss.png)

\---

# Environment



* Python 3.10
* PyTorch
* Torchvisio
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

Medical-AI-CBAM

│
├── train.py
├── test.py
├── dataset.py
├── parse_config.py
│
├── models
│   ├── resnet18.py
│   └── cbam.py
│
├── dataloader
│
├── trainer
│
├── utils
│
├── options
│
├── results
│   ├── confusion_matrix.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   └── gradcam
│
├── requirements.txt
│
└── README.md
```



\---

# Future Work


Future improvements may include:

- Exploring transformer-based architectures for medical image classification.
- Applying self-supervised learning methods.
- Evaluating the model on larger clinical datasets.
- Improving model interpretability.


\---


# Author



**Shangquan Fu**

Jiangnan University

Information and Computational Science

