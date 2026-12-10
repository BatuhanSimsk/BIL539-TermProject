# Confidence-Aware Hierarchical Classification of Breast Ultrasound Lesions

**BIL539 — Artificial Intelligence | Eskişehir Technical University**  
**Author:** Batuhan Şimşek  
**Current milestone:** M3 — Progress Report

## Overview

This project investigates hierarchical classification of breast ultrasound lesions using transfer learning, specialist networks, ensemble learning and confidence estimation. It also examines class imbalance, source confounding and error propagation through hierarchical decisions.

The system is a research prototype, not a clinically validated diagnostic tool.

## Project evolution

| Milestone | Main contribution |
|---|---|
| M1 | Research proposal, hierarchical classification design and evaluation plan. |
| M2 | Shared ResNet-18 backbone, classical and source-only baselines, preliminary experiments and bias analysis. |
| M3 | Revised pathology cohort, independent ResNet-34 specialist ensembles, balanced bagging, reconstructed baselines, calibration and routing analysis. |

M3 narrows the original heterogeneous subtype categories to four explicitly named pathologies. Historical M1/M2 scores are therefore not directly comparable with M3 scores; earlier architectures were reconstructed on the final cohort for comparison.

## Final architecture

```mermaid
flowchart TD
    X[Cropped ultrasound lesion] --> S[Stage 1: Benign vs. Malignant]
    S -->|Benign| B[Stage 2a: Benign specialist]
    S -->|Malignant| M[Stage 2b: Malignant specialist]
    B --> FA[Fibroadenoma]
    B --> C[Cyst]
    M --> IDC[IDC-NST]
    M --> MC[Metaplastic carcinoma]
```

Each stage uses three ImageNet-pretrained ResNet-34 networks with mean probability aggregation. The malignant specialist uses balanced bagging (minority-to-majority ratio 1:6) together with weighted cross-entropy. The final class is selected using hard routing at a parent probability threshold of 0.5. Joint leaf probabilities are also calculated for confidence estimation and analysis. Soft routing was evaluated but not adopted because its observed improvement was not reliably established.

## Dataset

The project uses [BUS-CoT](https://doi.org/10.6084/m9.figshare.30838715.v1). The final four-pathology cohort contains 2,184 images with frozen group-disjoint splits.

| Pathology | Train | Validation | Internal test | Total |
|---|---:|---:|---:|---:|
| Fibroadenoma | 710 | 142 | 143 | 995 |
| Cyst | 255 | 45 | 44 | 344 |
| IDC-NST | 552 | 111 | 111 | 774 |
| Metaplastic carcinoma | 33 | 11 | 27 | 71 |
| **Total** | **1,550** | **309** | **325** | **2,184** |

Raw images are not distributed here. Consult the original dataset license and source-specific permissions before redistribution. Expert additions were not independently clinically verified.

## M3 results

| Metric | Grouped 5-fold OOF | Internal test |
|---|---:|---:|
| Leaf accuracy | 81.74% | 75.69% |
| Leaf macro F1 | 0.7681 | 0.6629 |
| Hierarchical F1 | 0.8448 | 0.8185 |

On the internal test set, the parent classifier achieved 88.00% accuracy and 0.9295 ROC AUC. The malignant specialist remains limited by rare-class scarcity and source confounding.

### Reconstructed baselines (grouped OOF)

| Approach | Leaf macro F1 |
|---|---:|
| Majority | 0.1571 |
| Source-only | 0.5624 |
| Classical SVM | 0.4998 |
| M1 independent ResNet-18 | 0.6764 |
| M2 shared ResNet-18 | 0.6405 |
| Flat ResNet-18 (direct argmax) | 0.6717 |
| M3 final ensemble | 0.7681 |

These comparisons use the final taxonomy. The OOF results are adaptive development estimates, not independent nested validation. Historical test exposure and final model selection after observing test outcomes limit the independence of the internal test results. No external validation or clinical readiness is claimed.

## Repository and reproducibility

The [M3 directory](M3/) contains the minimal reproduction package, frozen manifests, saved experiment results, inference code and [progress report](M3/report/M3_Progress_Report.html).

| Notebook | Purpose |
|---|---|
| [01_Final_Training](M3/01_Final_Training.ipynb) | Train and assemble the final hierarchical ensemble. |
| [02_Baseline_Reconstruction](M3/02_Baseline_Reconstruction.ipynb) | Reconstruct historical and flat baselines. |
| [03_Final_Evaluation](M3/03_Final_Evaluation.ipynb) | Recompute results from saved predictions; optional Grad-CAM and model export. |

See the [M3 technical README](M3/README.md) for exact inputs, execution order, dependencies and verification limitations. Historical exploratory searches are represented by selected saved result archives rather than a complete rerunnable search pipeline.

### Quick start

```bash
cd M3
pip install -r requirements.txt
jupyter notebook
```

Install compatible PyTorch and torchvision builds for your environment. Open `03_Final_Evaluation.ipynb` to inspect saved results without retraining. Full training requires CUDA and the original `BUSCoT.zip` archive.

### Inference

Obtain `T06_Final_Hybrid.pt` from the project author and verify its SHA-256 using `M3/weights_sha256.txt`. The weights are not included in Git.

```bash
cd M3
python predict.py crop.png --weights T06_Final_Hybrid.pt
```

The input must be a cropped lesion image. The output includes the predicted pathology and probabilities; confidence is not a validated referral mechanism.

## Limitations and future work

- Rare malignant subtype scarcity and source-dependent shortcuts remain unresolved.
- The final ensemble increases computational cost relative to earlier single-backbone models.
- Calibration and probabilistic routing require further validation.
- Future work will investigate controlled stage-specific and hierarchy-aware optimization, with possible reconsideration of joint-probability-based decisions.

## Academic use

Prepared for BIL539 Artificial Intelligence. Dataset and pretrained model rights remain with their respective owners. See the milestone reports for methodological details and references.
