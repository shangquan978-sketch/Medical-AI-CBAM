\# Experimental Results





\## Dataset



Dataset:

Breast Ultrasound Images (BUSI)



Classes:

\- Benign

\- Malignant

\- Normal





\## Model Comparison





| Model | Accuracy | Precision | Recall | F1-score |

|------|----------|-----------|--------|----------|

| ResNet18 | 79% | 0.77 | 0.81 | 0.77 |

| ResNet18 + Weighted Loss | 84% | 0.82 | 0.83 | 0.82 |

| ResNet18 + CBAM | \*\*90%\*\* | \*\*0.89\*\* | \*\*0.88\*\* | \*\*0.88\*\* |





\## Observation



The introduction of CBAM improves feature representation ability by

focusing on important channel and spatial information.

