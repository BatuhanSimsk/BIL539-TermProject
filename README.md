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
| Stage 2a — Benign Subtypes | 89.30% | 83.15% | 87.24% |
| Stage 2b — Malignant Subtypes | 84.06% | 66.43% | 79.05% |

Stage-level specialist results are evaluated on samples belonging to the corresponding parent category. They should not be interpreted as end-to-end classification performance.

### Baseline Comparison

The following results were obtained using the reconstructed baselines under the final training-cohort OOF evaluation protocol.

| Method | Accuracy | Macro F1 | Hierarchical F1 |
|---|---:|---:|---:|
| Majority-class baseline | 45.81% | 15.71% | 54.03% |
| Source-only baseline | 56.90% | 56.24% | 63.26% |
| Handcrafted features + SVM | 65.55% | 49.98% | 70.13% |
| M1-style independent ResNet-18 models | 75.42% | 67.64% | 78.97% |
| M2-style shared-backbone model | 74.58% | 64.05% | 78.32% |
| Flat ResNet-18 classifier | 74.32% | 66.92% | 77.97% |
| **Final hierarchical ensemble** | **81.74%** | **76.81%** | **84.48%** |

These comparisons are based on reconstructed baselines rather than direct comparisons between historical milestone results obtained using different dataset configurations.

## 5. Project Milestones

| Milestone | Description |
|---|---|
| M1 — Proposal | Problem formulation, literature review, initial hierarchical architecture, and experimental planning. |
| M2 — Progress Report | Preliminary experiments, handcrafted baselines, shared-backbone learning, and initial performance evaluation. |
| M3 — Advanced Experiments | Dataset refinement, architecture selection, specialist training, class-imbalance experiments, balanced bagging, and final model development. |
| M4 — Extended Analysis and Presentation | Backbone and ensemble ablation, multi-metric checkpoint selection, hierarchical optimization, cost-sensitive evaluation, and statistical analysis. |
| M5 — Final Report | Consolidated methodology, final results, limitations, extended experimental findings, and reproducible model distribution. |

## 6. Extended Experimental Analysis

The project investigates several alternatives beyond the final architecture:

- ResNet-18 and ResNet-34 backbone comparisons.
- Single-model and multi-model ensemble configurations.
- Flat classification versus hierarchical classification.
- Shared-backbone versus independent specialist architectures.
- Class-weighted loss functions and balanced sampling.
- Balanced and source-aware bagging.
- Few-shot and embedding-based classification approaches.
- Confidence calibration and alternative routing strategies.
- Stage-specific and hierarchy-aware checkpoint selection.
- Weighted and class-balanced hierarchical evaluation.
- Cost-sensitive decision policies.
- Group-aware bootstrap and statistical sensitivity analysis.

The M4 experiments provide additional evidence about the trade-offs between overall classification performance, malignant sensitivity, minority-class recall, and computational complexity.

The final M3 architecture was retained because subsequent experiments did not establish sufficiently robust evidence to justify replacing it.

## 7. Installation

Python 3.12 is recommended.

The final inference and archived-metric verification workflow was successfully tested on Windows using Python 3.12, including installation in a clean virtual environment.

Clone the repository:

```bash
git clone https://github.com/BatuhanSimsk/BIL539-TermProject.git
cd BIL539-TermProject
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bat
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

A GPU is not required for the default inference and metric-verification workflow.

## 8. Quick Start — One-Command Execution

After installing the dependencies, run:

```bash
python run_all.py
```

The script performs the following operations:

1. Recalculates selected evaluation metrics from archived predictions.
2. Verifies consistency with the reported experimental results.
3. Downloads the final pretrained model from Hugging Face.
4. Verifies the model file using its SHA-256 checksum.
5. Loads the pretrained hierarchical ensemble.
6. Executes an inference smoke test using a synthetic image.

**No model retraining is required.**

The synthetic image is used exclusively to verify the technical functionality of the inference pipeline. Its prediction has no clinical meaning.

### Verify Experimental Metrics Only

```bash
python run_all.py --metrics-only
```

This mode does not require downloading the pretrained model.

Expected output:

```text
OOF            n=1550  macro F1=0.7681  hF1=0.8448  accuracy=81.74%
Validation     n= 309  macro F1=0.6938  hF1=0.8317  accuracy=79.61%
Internal test  n= 325  macro F1=0.6629  hF1=0.8185  accuracy=75.69%
```

The metric verification results are saved to:

```text
outputs/audit_results.json
```

### Run Inference on a Custom Image

```bash
python run_all.py --image path/to/image.png
```

The input should be a breast ultrasound lesion image with preprocessing characteristics consistent with the training data.

The output includes:

- Predicted histopathological class.
- Stage-level probabilities.
- Joint probabilities for all four leaf classes.
- Confidence score associated with the selected class.

The confidence score is a model-derived probability and should not be interpreted as a clinically validated measure of diagnostic certainty.

## 9. Pretrained Model

The final model weights are hosted separately on Hugging Face.

**Model repository:**  
https://huggingface.co/BatuhanSimsek/BUS-Hierarchical-ResNet34

**Model filename:**

```text
T06_Final_Hybrid.pt
```

**Approximate download size:** 768 MB.

The model is downloaded automatically during the first inference execution and stored in the local Hugging Face cache.

Subsequent executions can reuse the cached model.

The model repository is public, and authentication is not required for standard downloading.

Windows users may encounter Hugging Face warnings related to unauthenticated requests or symbolic-link support. These warnings do not necessarily indicate an inference failure.

## 10. Repository Contents

The repository contains the following main components:

| Component | Purpose |
|---|---|
| `run_all.py` | Main execution entry point |
| `inference.py` | Hierarchical model inference implementation |
| `predict.py` | Prediction utilities |
| `reproduce_m5.py` | Verification of archived experimental results |
| `requirements.txt` | Python dependencies |
| `weights_sha256.txt` | Final model integrity verification |
| `HF_MODEL_CARD.md` | Hugging Face model documentation |
| Training notebooks | Model training and baseline reconstruction |
| M4 experimental notebooks | Extended ablation and hierarchical optimization |
| Experimental archives | Recorded predictions, metrics, and analysis outputs |
| M5 report and figures | Final academic report |

The pretrained model weights are intentionally hosted on Hugging Face rather than stored directly in the GitHub repository.

## 11. Reproducibility

The project distinguishes between three levels of reproducibility:

**Inference reproducibility:** Running the final pretrained model on an input image without retraining.

**Evaluation reproducibility:** Recalculating selected reported metrics from archived predictions and experimental outputs.

**Training reproducibility:** Re-executing the training and experimental notebooks using the original dataset, appropriate dependencies, and sufficient computational resources.

The default `run_all.py` workflow supports the first two levels.

Full training reproduction requires the original dataset and appropriate hardware. Historical exploratory experiments may use different cohort configurations, and exact numerical reproducibility can depend on hardware, software versions, and random seeds.

## 12. Limitations

Several limitations should be considered when interpreting the results:

- Severe class imbalance, particularly for metaplastic carcinoma.
- Limited numbers of independent minority-class patient groups.
- Source-dependent image characteristics and potential dataset bias.
- Differences in acquisition devices, image quality, and annotation practices.
- Error propagation through hard hierarchical routing.
- Computational overhead associated with multi-model ensembles.
- Adaptive experimentation and historical exposure to internal evaluation results.
- Absence of independent external clinical validation.
- Uncertainty regarding the generalizability of hypothetical hierarchical weights and misclassification costs.

The internal test partition should not be interpreted as a completely untouched external validation cohort.

The extended statistical analyses are exploratory and do not establish universal superiority of the final architecture or alternative decision policies.

## 13. Ethics and Responsible Use

This project was developed exclusively for academic research and educational purposes.

The model has not undergone clinical validation, prospective evaluation, or regulatory approval.

**It must not be used as a substitute for professional medical diagnosis, clinical judgment, or patient-management decisions.**

The original ultrasound data remain subject to their respective dataset and source-specific licensing conditions. The repository does not grant additional rights over third-party medical images or annotations.

Dataset identifiers and derived experimental records must be handled in accordance with applicable privacy, ethical, and data-use requirements.

## 14. Citation

If you refer to this project, please cite the final project report:

```bibtex
@misc{simsek2027hierarchical,
  author       = {Şimşek, Batuhan},
  title        = {Confidence-Aware Hierarchical Classification
                  of Breast Ultrasound Lesions},
  year         = {2027},
  howpublished = {BIL539 Artificial Intelligence Term Project,
                  Eskişehir Technical University},
  url          = {https://github.com/BatuhanSimsk/BIL539-TermProject},
  note         = {Unpublished academic project report}
}
```

Please also cite the original dataset and relevant third-party methods when using their respective resources.

Complete academic references are provided in the final project report.

## 15. Acknowledgments

This project was conducted as part of the BIL539 Artificial Intelligence course at Eskişehir Technical University.

The author acknowledges the researchers and institutions responsible for the original breast ultrasound datasets, the PyTorch and torchvision development communities, and the open-source scientific computing ecosystem.

Hugging Face is used for pretrained model distribution.

---

**Author:** Batuhan Şimşek  
**Academic Year:** 2026–2027  
**Project Status:** Completed — M5 Final Submission  
**Intended Use:** Academic Research and Education
