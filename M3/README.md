# Confidence-Aware Hierarchical Classification of Breast Ultrasound Lesions — M3
BIL539 Artificial Intelligence | Eskişehir Technical University

Research prototype only, not a clinical diagnostic system. Four selected pathologies: fibroadenoma, cyst, invasive breast carcinoma of no special type, metaplastic carcinoma. Final cohort: 2,184 images (1,550 train / 309 validation / 325 internal test). The larger frozen manifest is retained for provenance. Expert additions were not independently clinically verified.

## Quick start
Python 3.10+ recommended. Install compatible PyTorch/torchvision builds for your CUDA or CPU environment, then `pip install -r requirements.txt`. Launch Jupyter from this folder (or set BUS_ROOT to its absolute path). Colab users should mount Drive and set BUS_ROOT explicitly before running notebooks. Training requires CUDA, ImageNet pretrained weights (download/cache), and the original BUSCoT.zip. Obtain the original archive from https://doi.org/10.6084/m9.figshare.30838715.v1 and check its license and source-specific redistribution terms. Place it in this folder without repacking. No raw dataset or model weights are distributed here. Review metadata and report images for redistribution permissions before publishing publicly.

## Three notebooks
1. `01_Final_Training.ipynb`: original weight-freeze training followed by balanced bagging training. Part A trains nine original models, Part B reuses six and trains three new malignant specialists. The fixed epoch budgets are derived from included historical CV archives. Part B evaluates validation and internal test after locking weights. Do not tune on test results.
2. `02_Baseline_Reconstruction.ipynb`: grouped five-fold training of historical and flat baselines on the final taxonomy; requires raw data and CUDA for deep baselines.
3. `03_Final_Evaluation.ipynb`: recomputes metrics and bootstrap comparisons from saved predictions, no GPU or raw data required by default. Set RUN_CAM and EXPORT_WEIGHTS to True only after training to regenerate validation Grad-CAM and export weights. These options require locked checkpoints; CAM also requires raw data.

Run evaluation first if you only want to inspect reported results. Run training in a separate copy of this folder: training and evaluation notebooks can overwrite historical analysis archives with newly generated outputs. Reproduced weights may differ across hardware/software. The original archives are evidence, not a guarantee of bitwise retraining.

## Inference
Obtain `T06_Final_Hybrid.pt` from the project author (Drive: BUS_Clean_Restart/t06_final_closeout_v1/). The author should add a permitted download link before submission. Verify SHA-256 against `weights_sha256.txt`. Then run:

```sh
python predict.py crop.png --weights T06_Final_Hybrid.pt
```
Input must be an already cropped ultrasound lesion. The nine networks produce mean branch probabilities and joint leaf probabilities; hard routing at 0.5 determines the label. Confidence is not a validated referral decision.

## Evidence and dependencies
All analysis ZIPs are retained byte-for-byte. The final hyperparameter and bagging archives are direct training dependencies. Final weights, original test, final bagging, baseline and stage-specific what-if archives support the evaluation notebook. The decision optimization archive preserves the validation-only routing/calibration evidence; its historical search notebook is omitted to minimize notebook count. The historical OOF candidate search is not rerun by this package; its saved predictions are used. Final closeout archive contains reported metrics, plots and export metadata. Report HTML and relative figures are in report/. Add the final PDF if required by the course.

| Evaluation | Leaf macro F1 | Hierarchical F1 |
|---|---:|---:|
| Adaptive grouped OOF | 0.7681 | 0.8448 |
| Internal held-out test | 0.6629 | 0.8185 |

The OOF estimate is adaptive, not nested independent validation. Test results were historically exposed and influenced final model choice; no external validation is claimed. Source confounding and rare malignant subtype performance remain limitations. Bootstrap intervals are descriptive and not adjusted for multiple comparisons.

## Verification status
Notebook Python syntax, archive integrity, frozen manifest/fold hashes and training reference archive hashes checked. CPU evaluation reached metric generation and bootstrap; full bootstrap execution was not completed in the packaging environment. GPU training, raw image verification and weight-based inference were not run here because the raw archive and model weights are unavailable. Requirements are dependency names, not a tested pinned environment.
