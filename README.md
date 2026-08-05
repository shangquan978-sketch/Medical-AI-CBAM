# Medical-AI-CBAM

## Explainable breast-ultrasound image classification with ResNet18-CBAM

This project studies three-class classification of breast ultrasound images (normal, benign, and malignant) on the public **BUSI** dataset. A CBAM attention module is inserted after ResNet18 layer2, and Grad-CAM is used to inspect the image regions contributing to a prediction.

> **Research use only.** This repository is an educational research project, not a clinical decision-support system. Its results must not be used for diagnosis or treatment.

## What makes the experiments reliable

- A fixed-seed, **stratified 70% / 15% / 15%** train/validation/test split is written to `splits.json`.
- Only the training split receives random augmentation; validation and test images use deterministic preprocessing.
- Class weights are calculated from the training split, rather than chosen manually.
- The checkpoint is selected by validation macro-F1; the test split is evaluated once after selection.
- Training history, per-class metrics, macro one-vs-rest AUC, and a confusion matrix are saved under `results/`.

## Latest held-out test results

The following results were obtained once on the fixed, untouched test split (`n = 117`) after model selection on the validation split.

| Metric | Score |
| --- | ---: |
| Accuracy | 91.45% |
| Macro F1 | 90.84% |
| Macro one-vs-rest AUC | 98.31% |
| Malignant recall | 93.55% |

Per-class F1 scores are 89.47% (normal), 92.42% (benign), and 90.63% (malignant). Full metrics are available in [`results/metrics.json`](results/metrics.json).

![Test-set confusion matrix](results/confusion_matrix.png)

## Dataset

Download the BUSI dataset from its official source and arrange images as follows. Mask images containing `_mask` in their filename are excluded automatically.

```text
dataset/
├── normal/
├── benign/
└── malignant/
```

Please cite the original BUSI dataset paper/source in any report, presentation, or derivative research.

## Installation

```bash
pip install -r requirements.txt
```

The model uses ImageNet-pretrained ResNet18 weights supplied by torchvision. The first run may need to download those weights.

## Reproduce an experiment

```bash
python split_dataset.py
python train.py
python test.py
```

`split_dataset.py` creates `splits.json`; keep this file with your experiment results so that another person can reproduce the exact data split. `test.py` creates:

```text
results/
├── best_model_cbam.pth
├── training_history.json
├── training_loss.png
├── training_accuracy.png
├── metrics.json
├── classification_report.txt
└── confusion_matrix.png
```

## Five-fold ablation study

The fixed test split is not used in this stage. The script combines the training and validation samples into a 663-image development set and performs stratified five-fold cross-validation for four controlled configurations.

```bash
python cross_validate.py --config all
```

The command creates `results/cv_summary.csv` plus per-fold files under `experiments/cross_validation/`. It compares the ResNet18 baseline, weighted loss, CBAM, and their combination under the same protocol.

After choosing the best configuration from cross-validation, retrain it once on all development data and then evaluate the untouched test split once:

```bash
python train_final.py --config cbam_weighted
python test.py --config cbam_weighted --checkpoint results/final_cbam_weighted.pth
```

## Method

```text
BUSI image → preprocessing / train-only augmentation → ResNet18 stages 1–2
          → CBAM (channel attention + spatial attention) → ResNet18 stages 3–4
          → global average pooling → three-class classifier
```

The optimizer is AdamW with weight decay. Early stopping and learning-rate reduction monitor validation macro-F1, which better reflects performance across imbalanced classes than accuracy alone.

## Reporting results responsibly

Do not copy older, single-run results into a report after changing the experimental pipeline. Run the three commands above and report the values in `results/metrics.json`, including per-class precision/recall/F1, accuracy, macro-F1, and macro AUC. For a stronger research claim, repeat the pipeline with five stratified folds and report mean +/- standard deviation.

## Suggested next research steps

1. Compare ResNet18, ResNet18 + SE, and ResNet18 + CBAM under the same splits.
2. Quantify Grad-CAM overlap with BUSI lesion masks to test whether attention aligns with lesions.
3. Add confidence/uncertainty-based referral for low-confidence predictions.
4. Validate on a second public dataset before making generalization claims.

## Author

Shangquan Fu, Jiangnan University — Information and Computational Science
