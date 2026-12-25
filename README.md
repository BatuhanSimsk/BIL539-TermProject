# Confidence-Aware Hierarchical Classification of Breast Ultrasound Lesions

**BIL539 — Artificial Intelligence | Term Project | 2026–2027**

**Author:** Batuhan Şimşek  
**Institution:** Eskişehir Technical University  
**Framework:** PyTorch  
**Final milestone:** M5 — Final Report

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E)](https://huggingface.co/BatuhanSimsek/BUS-Hierarchical-ResNet34)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Purpose](https://img.shields.io/badge/Purpose-Academic%20Research-lightgrey)

---

## 1. Project Overview

This project investigates confidence-aware hierarchical classification of breast ultrasound lesions using deep learning.

Instead of treating all histopathological categories as independent classes in a conventional flat classification problem, the proposed approach decomposes the task into three specialized binary classification stages.

The main objectives are to:

- Distinguish benign and malignant breast ultrasound lesions.
- Perform subtype classification through specialized classification branches.
- Investigate the effects of hierarchical learning, ensemble size, backbone architecture, and class imbalance.
- Evaluate prediction confidence and hierarchical error severity.
- Analyze source-dependent bias and minority-class performance.
- Provide a reproducible inference and evaluation pipeline without requiring model retraining.

The repository contains the implementation and experimental artifacts developed throughout the M1–M5 milestones of the BIL539 Artificial Intelligence term project.

## 2. Final Model Architecture

The final model consists of three independent classification stages, each implemented using an ensemble of three ImageNet-pretrained ResNet-34 networks.

```mermaid
flowchart TD
    A[Breast Ultrasound Image] --> S[Stage 1: Benign vs. Malignant]
    S -->|Benign| B[Stage 2a: Benign Specialist]
    S -->|Malignant| M[Stage 2b: Malignant Specialist]
    B --> FA[Fibroadenoma]
    B --> C[Cyst]
    M --> IDC[IDC-NST]
    M --> MC[Metaplastic Carcinoma]
```

| Stage | Classification Task | Architecture |
|---|---|---|
| Stage 1 | Benign vs. Malignant | 3 × ResNet-34 |
| Stage 2a | Fibroadenoma vs. Cyst | 3 × ResNet-34 |
| Stage 2b | IDC-NST vs. Metaplastic Carcinoma | 3 × ResNet-34 |

The complete model contains nine independently trained networks and approximately 191.6 million parameters.

Stage 2b incorporates balanced bagging with a minority-to-majority sampling ratio of 1:6 to mitigate severe class imbalance.

Predictions are generated through hard hierarchical routing with a fixed decision threshold of 0.5. Ensemble probabilities are averaged within each stage.

Joint leaf probabilities are additionally calculated to provide confidence information for the four final classes.

## 3. Dataset

The project uses breast ultrasound data derived from the BUS-CoT dataset.

**Original dataset:**  
https://doi.org/10.6084/m9.figshare.30838715.v1

Following exploratory experiments, data auditing, and taxonomy refinement, the final experimental cohort was restricted to four explicitly defined histopathological categories.

| Class | Parent Category | Total Images | Training | Validation | Internal Test |
|---|---|---:|---:|---:|---:|
| Fibroadenoma (FA) | Benign | 995 | 710 | 142 | 143 |
| Cyst | Benign | 344 | 255 | 45 | 44 |
| IDC-NST | Malignant | 774 | 552 | 111 | 111 |
| Metaplastic carcinoma (MC) | Malignant | 71 | 33 | 11 | 27 |
| **Total** | | **2,184** | **1,550** | **309** | **325** |

IDC-NST refers to invasive breast carcinoma of no special type.

The final protocol uses group-aware data partitioning and five-fold cross-validation within the training partition. Group identifiers and duplicate-detection information were used to reduce the risk of data leakage across partitions.

The raw ultrasound dataset is not distributed through this repository. Users must obtain the original dataset separately and comply with its applicable licensing and usage conditions.

## 4. Final Results

### End-to-End Hierarchical Classification

| Evaluation Partition | Samples | Accuracy | Macro F1 | Hierarchical F1 |
|---|---:|---:|---:|---:|
| Out-of-Fold (OOF) | 1,550 | 81.74% | 76.81% | 84.48% |
| Validation | 309 | 79.61% | 69.38% | 83.17% |
| Internal Test | 325 | 75.69% | 66.29% | 81.85% |

### Stage-Level Internal Test Performance

| Stage | Accuracy | Macro F1 | ROC AUC |
|---|---:|---:|---:|
| Stage 1 — Benign/Malignant | 88.00% | 87.78% | 92.95% |
| Stage 2a — Ben
