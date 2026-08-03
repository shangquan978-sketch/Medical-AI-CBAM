# Medical-AI-CBAM

## 基于CBAM注意力机制的乳腺超声图像智能分类研究



## 项目简介

本项目基于深度学习方法，实现乳腺超声图像自动分类任务。

针对医学影像中病灶区域关注不足以及类别不平衡问题，
本文以ResNet18为基础网络，引入卷积注意力模块CBAM
(Convolutional Block Attention Module)，增强模型对关键区域特征的提取能力。



## 数据集

采用公开乳腺超声数据集：

Breast Ultrasound Images Dataset (BUSI)



数据包含三类：

* Normal
* Benign
* Malignant



实验数据划分：

Train:
546 images

Validation/Test:
117 images



## 方法流程

BUSI Dataset

&#x20;   |

Image preprocessing

&#x20;   |

ResNet18 Backbone

&#x20;   |

CBAM Attention Module

&#x20;   |

Classification Head

&#x20;   |

Normal / Benign / Malignant







\## 模型结构





Baseline:



ResNet18





Improved:



ResNet18 + CBAM







主要改进：



1\. 引入CBAM空间-通道注意力机制

2\. 使用Weighted Cross Entropy缓解类别不平衡

3\. 使用AdamW优化器提升训练稳定性

4\. 使用Early Stopping避免过拟合







\## 实验结果





| Model | Accuracy | Macro F1 |

| ---- | ---- | ---- |

| ResNet18 | 79% | 0.77 |

| ResNet18 + Weighted Loss | 84% | 0.82 |

| ResNet18 + CBAM | \*\*89%\*\* | \*\*0.88\*\* |







\## Confusion Matrix



结果：
[[17 1 1]
[6 51 2]
[0 3 36]]



## 环境


Python 3.10

PyTorch

Torchvision

Scikit-learn

OpenCV



## 运行方法


安装依赖：

```bash
pip install -r requirements.txt

训练：

python train.py

测试：

python test.py


项目结构
Medical-AI-CBAM

├── models
│   ├── resnet18.py
│   └── cbam.py
│
├── train.py
├── test.py
├── dataset
├── results
└── README.md

Future Work
Grad-CAM模型可解释性分析
更深层CNN网络实验
Transformer医学影像模型探索
Author

shangquan978-sketch

Jiangnan University

Information and Computational Science

