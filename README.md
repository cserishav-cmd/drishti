# DRISHTI 1.0 — Leaf Species Classification

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Model](https://img.shields.io/badge/Model-MobileNetV3--Large-blue.svg)](https://pytorch.org/vision/stable/models/mobilenet_v3.html)
[![Model Size](https://img.shields.io/badge/Model%20Size-8.15%20MB%20%2F%2050%20MB-success.svg)]()
[![Model ID](https://img.shields.io/badge/Model%20ID-D56F--565A--35-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)]()

Official submission repository for **Team Omni** in the **DRISHTI 1.0 Leaf Species Classification Challenge**.

---

## 📌 Project Overview

**DRISHTI 1.0** is an offline computer vision challenge designed to classify leaf photographs into five distinct botanical species (`sp-01`, `sp-02`, `sp-03`, `sp-04`, `sp-05`) from a labelled dataset of 2,544 images under strict operational constraints:

- **Model Size Rule:** Total model checkpoint weights must strictly not exceed **50.0 MB**.
- **100% Offline Inference:** Model execution and prediction pipelines must run with zero internet connection, requiring all weights and preprocessors to be bundled locally without runtime downloads.
- **Leakage-Controlled Evaluation:** Multi-angle photographs of the same specimen require clustered grouping to avoid data leakage between train and validation splits.

---

## 🏆 Key Results & Metrics

| Evaluation Stage | Accuracy | Macro-F1 | Notes |
|:---|:---:|:---:|:---|
| **Grouped Validation (Standard)** | **96.00%** | **0.9600** | StratifiedGroupKFold (Fold 0, 575 val images) |
| **Grouped Validation (+ Flip-TTA)** | **96.70%** | **0.9668** | Test-Time Augmentation (H-flip, V-flip, HV-flip) |
| **Demo Test 1 (`demo_test_1`)** | **100.00%** | **1.0000** | 10 verification images |
| **Demo Test 2 (`demo_test_2`)** | **100.00%** | **1.0000** | 10 verification images |
| **Challenge Rounds (Test 1A/B, 2A/B)** | **Completed** | **Verified** | Verified with official `check_submission.py` |

### Per-Class F1 Scores (Grouped Validation)
- `sp-01`: **0.9934**
- `sp-02`: **0.9957**
- `sp-03`: **0.9655**
- `sp-04`: **0.9404**
- `sp-05`: **0.9315**

---

## 🧠 Model Architecture & Design

We employ an ImageNet-pretrained **MobileNetV3-Large** backbone optimized for high discriminative power with low latency and compact memory footprint.

```
Input Image (3 x 224 x 224)
  │
  ▼
MobileNetV3-Large Backbone (Features: 960 channels)
  │
  ▼
AdaptiveAvgPool2d (1 x 1)
  │
  ▼
Custom Classification Head:
  ├── Linear(in_features=960, out_features=1280)
  ├── Hardswish()
  ├── Dropout(p=0.3)
  └── Linear(in_features=1280, out_features=5)
  │
  ▼
Class Probabilities: [sp-01, sp-02, sp-03, sp-04, sp-05]
```

- **Total Parameters:** ~4.21 Million
- **Storage Format:** Compact FP16 state dictionary
- **File Size:** **8.15 MB** (well under the 50.0 MB threshold)
- **Model Verification Hash (Model ID):** `D56F-565A-35`

---

## 🛡️ Leakage Control & Grouped Validation

Each leaf specimen in the wild contains multiple captures under varying lighting, orientation, and zoom. A naïve random train/validation split places near-duplicate images across both sets, resulting in overly optimistic validation scores.

To prevent data leakage:
1. **Feature Extraction:** Deep representations are extracted for all 2,544 training images using a frozen ImageNet-pretrained **ResNet-50** backbone.
2. **Agglomerative Clustering:** Within each species class, cosine distance clustering merges near-identical specimen photographs using a distance threshold of `0.50`.
3. **StratifiedGroupKFold ($K=5$):** Groups are held out intact in either training (1,969 images) or validation (575 images).
4. **Validation Check:**
   - Group overlap: **0%**
   - Validation images with nearest train neighbor cosine similarity $> 0.90$: **0.0%**
   - Median nearest neighbor similarity: **0.627**

---

## 🏋️ Training Recipe

Training is carried out in two phased stages:

1. **Phase 1 — Head Warm-Up (3 epochs):**
   - Backbone frozen; only the newly initialized classifier head is trained.
   - Learning rate: $1 \times 10^{-3}$ with AdamW.
2. **Phase 2 — Full Fine-Tuning (9–20 epochs):**
   - Backbone unfrozen with layer-wise differential learning rates:
     - Stem & early blocks: $5 \times 10^{-5}$
     - Middle/late blocks: $2 \times 10^{-4}$
     - Classification head: $5 \times 10^{-4}$
   - Cosine annealing learning rate scheduling.
   - **Label Smoothing:** 0.1 to guard against overconfidence.
   - **Automatic Mixed Precision (AMP):** Enabled for GPU acceleration.
   - **Gradient Clipping:** Maximum norm 1.0.
   - **Regularization:** Random Resized Crop, Horizontal/Vertical Flips, Color Jitter, Random Rotation, Random Erasing, Weight Decay ($2 \times 10^{-2}$).

---

## 📁 Repository Structure

```text
├── check_submission.py                  # Official DRISHTI 1.0 submission & size validator
├── requirements.txt                     # Python package dependencies
├── README.md                            # Comprehensive project documentation
├── omni_drishti.ipynb                   # End-to-end training, grouping & validation notebook
├── omni_offline.ipynb                   # Fully offline inference & test generation notebook
├── demo_test1_true_label.csv            # Ground truth labels for Demo Test 1
├── demo_test2_true_label.csv            # Ground truth labels for Demo Test 2
│
├── trained_model/                       # Trained model artifacts (<50 MB)
│   ├── model.pt                         # Compact FP16 MobileNetV3-Large checkpoint (8.15 MB)
│   ├── classes.json                     # Class-to-index mapping dictionary
│   ├── Final_OmniFIT.ipynb              # Production training pipeline on full dataset
│   └── leaf_embeddings.npz              # Clustered ResNet50 embeddings for grouping
│
├── Deliverables/                        # Competition deliverables package
│   ├── check_submission.py              # Participant checker script
│   ├── demo_pytorch.ipynb               # Reference PyTorch demonstration notebook
│   ├── demo_keras.ipynb                 # Reference Keras demonstration notebook
│   ├── DRISHTI 1.0 — Participant...pdf  # Official participant guide & rulebook
│   ├── demo_test_1/                     # 10 test verification images (Set 1)
│   └── demo_test_2/                     # 10 test verification images (Set 2)
│
├── Omni_predictions_test1A.csv          # Challenge submission predictions (Test 1A)
├── Omni_predictions_test1B.csv          # Challenge submission predictions (Test 1B)
├── Omni_predictions_test2A.csv          # Challenge submission predictions (Test 2A)
└── Omni_predictions_test2B.csv          # Challenge submission predictions (Test 2B)
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and set up a Python 3.11 or 3.12 environment:

```bash
git clone https://github.com/cserishav-cmd/drishti.git
cd drishti

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate       # On Linux/macOS
# or: .\venv\Scripts\Activate.ps1 # On Windows PowerShell

# Install dependencies
pip install -r requirements.txt
```

### 2. Offline Inference Pipeline

To run inference on an unseen folder of images completely offline:

```python
import os, torch
import pandas as pd
from PIL import Image
from torchvision import models, transforms

# 1. Load checkpoint
ckpt = torch.load("trained_model/model.pt", map_location="cpu")
CLASSES = ckpt["classes"]
IMG_SIZE = ckpt["img_size"]
NORM_MEAN = ckpt.get("mean", [0.485, 0.456, 0.406])
NORM_STD  = ckpt.get("std",  [0.229, 0.224, 0.225])

# 2. Rebuild architecture
model = models.mobilenet_v3_large(weights=None)
in_f = model.classifier[3].in_features
model.classifier[2] = torch.nn.Dropout(0.0)
model.classifier[3] = torch.nn.Linear(in_f, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

# 3. Preprocessing (Resize 256 -> CenterCrop 224 -> Normalize)
eval_tf = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.143)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])

# 4. Predict with Flip Test-Time Augmentation (TTA)
TEST_DIR = "Deliverables/demo_test_1"
files = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))

filenames, predictions = [], []
with torch.no_grad():
    for name in files:
        img = Image.open(os.path.join(TEST_DIR, name)).convert("RGB")
        x = eval_tf(img).unsqueeze(0)
        views = [x, torch.flip(x, (3,)), torch.flip(x, (2,)), torch.flip(x, (2, 3))]
        pred_idx = sum(model(v).softmax(1) for v in views).argmax(1).item()
        filenames.append(name)
        predictions.append(CLASSES[pred_idx])

# 5. Export submission CSV (must have columns: filename,label)
out_csv = "omni_prediction_test1.csv"
pd.DataFrame({"filename": filenames, "label": predictions}).to_csv(out_csv, index=False)
print(f"Generated {out_csv} with {len(filenames)} predictions.")
```

---

## 🔍 Validation & Submission Checker

Run the official challenge validator before submission to verify that:
1. Every test file has exactly one prediction.
2. The CSV headers match `filename,label`.
3. The model weight size complies with the 50.0 MB ceiling.
4. Generates the official **MODEL ID**.

```bash
python check_submission.py omni_prediction_test1.csv Deliverables/demo_test_1 --model trained_model/model.pt
```

**Expected Output:**
```text
DRISHTI 1.0 submission check
----------------------------------------------------
  CSV        : 10 rows, one per image. OK
  Model      :
               model.pt  8.15 MB
               total 8.15 MB of 50 MB
  Caches     : pretrained weights found on this machine:
                 21.11 MB  C:\Users\...\mobilenet_v3_large-5c1a4163.pth
----------------------------------------------------
  NOTE  If your prediction code loads any of the files above, they count towards your 50 MB. Pass them with --model as well.

  READY
  MODEL ID: D56F-565A-35

  Show this screen when you hand in your file.
```

---

## 👥 Team

- **Team Name:** Omni (`omni`)
- **Challenge:** DRISHTI 1.0
- **Repository:** [https://github.com/cserishav-cmd/drishti](https://github.com/cserishav-cmd/drishti)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
