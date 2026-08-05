# Medical-AI-CBAM

Reproducible and explainable three-class breast-ultrasound classification with ResNet18, CBAM attention, and class-weighted loss.

> **Research use only.** This educational project is not a medical device and must not be used for diagnosis or treatment.

## Overview

Breast ultrasound images can contain speckle noise, blurred lesion boundaries, and substantial class imbalance. This project investigates whether a Convolutional Block Attention Module (CBAM) and class-weighted cross-entropy improve a pretrained ResNet18 classifier on the public BUSI dataset.

This repository is adapted from Tianqing Li's MIT-licensed [breast ultrasound lesion segmentation project](https://github.com/tqxli/breast_ultrasound_lesion_segmentation_PyTorch). The upstream repository provides a PyTorch framework for lesion segmentation with models such as ResUNet and Attention UNet. This derivative work repurposes the framework for **normal/benign/malignant image classification** and introduces a separate classification model, evaluation protocol, and experimental study.

The repository includes:

- a reproducible stratified train/validation/test split;
- train-only image augmentation and automatically calculated class weights;
- five-fold stratified cross-validation;
- controlled ablation experiments;
- final held-out test evaluation;
- confusion-matrix and Grad-CAM visualizations.

## Experimental protocol

The 780 non-mask BUSI images are divided with random seed 42:

| Split | Images | Purpose |
| --- | ---: | --- |
| Development set | 663 | Five-fold cross-validation and final training |
| Held-out test set | 117 | Final evaluation |

The development set consists of the original training and validation partitions in `splits.json`. All four ablation configurations use the same five stratified folds, optimizer, augmentation, and stopping rule. The final configuration is trained for 29 epochs on all 663 development images, based on the mean best epoch found during cross-validation.

## Method

```text
BUSI image
  -> train-only augmentation / deterministic evaluation preprocessing
  -> ImageNet-pretrained ResNet18 stages 1-2
  -> CBAM channel and spatial attention
  -> ResNet18 stages 3-4
  -> global average pooling
  -> three-class classifier
```

The final model uses AdamW, class-weighted cross-entropy, learning-rate reduction, and model selection based on validation macro-F1.

## Five-fold ablation results

Values are mean +/- sample standard deviation across five stratified folds on the 663-image development set.

| Model | Accuracy | Macro-F1 | Macro-AUC | Malignant recall |
| --- | ---: | ---: | ---: | ---: |
| ResNet18 | 89.88% +/- 3.87% | 89.12% +/- 4.58% | 96.15% +/- 2.20% | **85.48% +/- 7.45%** |
| ResNet18 + Weighted Loss | 89.28% +/- 3.43% | 88.29% +/- 3.53% | **96.58% +/- 1.80%** | 83.83% +/- 8.38% |
| ResNet18 + CBAM | 89.58% +/- 3.79% | 88.69% +/- 4.48% | 95.50% +/- 2.54% | 82.75% +/- 13.63% |
| **ResNet18 + CBAM + Weighted Loss** | **91.10% +/- 3.61%** | **90.39% +/- 4.08%** | 96.31% +/- 2.18% | 84.92% +/- 6.38% |

CBAM or weighted loss alone did not consistently improve macro-F1. Their combination achieved the highest mean accuracy and macro-F1, suggesting a complementary effect under this experimental protocol. Full-precision values are provided in [`results/cv_summary.csv`](results/cv_summary.csv).

## Final held-out test results

The selected combined model was retrained on all development images and evaluated on the fixed 117-image test split.

| Metric | Score |
| --- | ---: |
| Accuracy | **92.31%** |
| Macro precision | 90.18% |
| Macro recall | 91.42% |
| Macro-F1 | **90.72%** |
| Macro one-vs-rest AUC | **98.67%** |
| Malignant recall | 90.32% |

Per-class F1 scores are 85.71% (normal), 94.66% (benign), and 91.80% (malignant). Of 117 test images, 108 were classified correctly. Detailed results are available in [`results/metrics.json`](results/metrics.json) and [`results/classification_report.txt`](results/classification_report.txt).

![Final held-out test confusion matrix](results/confusion_matrix.png)

## Dataset preparation

Download the public BUSI dataset and arrange it as follows. Files containing `_mask` are excluded automatically.

```text
dataset/
|-- normal/
|-- benign/
`-- malignant/
```

The image data are not redistributed in this repository. Please cite the original BUSI publication when using the dataset:

> Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. Data in Brief. 2020;28:104863.

## Installation

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

The first run may download ImageNet-pretrained ResNet18 weights from torchvision.

## Reproduce the experiments

Create the fixed stratified split:

```bash
python split_dataset.py
```

Run all four five-fold ablation configurations:

```bash
python cross_validate.py --config all
```

Alternatively, configurations can be run separately:

```bash
python cross_validate.py --config baseline
python cross_validate.py --config weighted_loss
python cross_validate.py --config cbam
python cross_validate.py --config cbam_weighted
```

Train the selected configuration on the full development set and evaluate it:

```bash
python train_final.py --config cbam_weighted
python test.py --config cbam_weighted --checkpoint results/final_cbam_weighted.pth
```

Model checkpoints and dataset images are intentionally excluded from Git version control.

## Main project structure

```text
Medical-AI-CBAM/
|-- dataset.py
|-- split_dataset.py
|-- train.py
|-- test.py
|-- cross_validate.py
|-- train_final.py
|-- gradcam.py
|-- models/
|   |-- resnet18.py
|   `-- cbam.py
|-- experiments/
|   `-- cross_validation/
|-- results/
|   |-- cv_summary.csv
|   |-- metrics.json
|   |-- classification_report.txt
|   `-- confusion_matrix.png
|-- splits.json
`-- requirements.txt
```

## Limitations

- Results are based on a relatively small public dataset and require external validation.
- Cross-validation performance varies across folds, especially for malignant recall.
- Grad-CAM indicates model attention but does not prove clinical interpretability.
- The system has not been evaluated prospectively or in a clinical workflow.

## Attribution and contributions

The original framework is from [tqxli/breast_ultrasound_lesion_segmentation_PyTorch](https://github.com/tqxli/breast_ultrasound_lesion_segmentation_PyTorch), Copyright (c) 2021 Tianqing Li, and is used under the MIT License.

Modifications and experimental extensions by **Shangquan Fu** include:

- repurposing the upstream segmentation-oriented framework for three-class image classification;
- implementing the ResNet18-CBAM classification model;
- constructing reproducible stratified dataset splits;
- correcting train-only augmentation and calculating class weights automatically;
- implementing five-fold cross-validation and four controlled ablation configurations;
- retraining the selected model on the full development set and evaluating it on a fixed held-out test split;
- reporting per-class metrics, macro-F1, macro-AUC, confusion matrices, and reproducibility artifacts.

Shangquan Fu  
Jiangnan University, Information and Computational Science

## License

This derivative project is released under the MIT License. The original copyright notice is retained in [`LICENSE`](LICENSE), and dataset usage remains subject to the terms of the original BUSI source.
