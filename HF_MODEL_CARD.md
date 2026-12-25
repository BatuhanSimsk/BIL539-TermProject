---
pipeline_tag: image-classification
library_name: pytorch
tags:
- breast-ultrasound
- hierarchical-classification
---
# Confidence-Aware Hierarchical Classification of Breast Ultrasound Lesions
Research model: nine ResNet-34 networks, three per stage, hard routing at 0.5. Classes: fibroadenoma, cyst, invasive breast carcinoma of no special type, metaplastic carcinoma. Input: lesion crop, RGB, 224×224, ImageNet normalization. Internal test (325 images): macro F1 0.6629, hierarchical F1 0.8185, accuracy 75.69%. Historical test exposure and source confounding limit interpretation. Not clinically validated; not intended for diagnosis. Code and detailed data provenance: https://github.com/BatuhanSimsk/BIL539-TermProject . License subject to verification of upstream rights.
