# 🎓 Smart Attendance System — AI Command Center

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Stacking%20Ensemble-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command%20Center-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/SQLite-Attendance%20DB-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

An end-to-end **Open-Set Facial Recognition Attendance System** engineered for real-time classroom deployment. It combines **ResNet-34 128-d face embeddings**, **unsupervised K-Means outlier pruning**, a **Two-Level Out-of-Fold Stacking Ensemble**, a **Dual-Stage Open-Set Verification Gate** (Stacking Probability + Euclidean Centroid Distance), **EAR Blink Anti-Spoofing**, and a **Streamlit AI Command Center** with late-arrival tracking and at-risk student alerts.

---

## 🏗️ System Architecture

```text
┌───────────────────┐     ┌───────────────────────┐     ┌───────────────────────────────┐
│  1. Data Capture  │────▶│  2. Feature Extract   │────▶│    3. Train & Calibrate       │
│  collect.py       │     │  extract.py           │     │    train.py / ensemble.py     │
│  get_lfw.py       │     │  • HOG + ResNet-34    │     │    • K-Means Outlier Pruning  │
│  • 7 poses × 5    │     │  • 128-d Embeddings   │     │    • 2D PCA Cluster Map       │
│  • 1-face lock    │     │  • 6 Augmentations    │     │    • StratifiedGroupKFold CV  │
└───────────────────┘     │  • Parallel + Cached  │     │    • OOF Stacking + Centroids │
                          └───────────────────────┘     └───────────────┬───────────────┘
                                                                        │ models/ensemble.pkl
┌───────────────────┐     ┌───────────────────────┐                     ▼
│ 5. Command Center │◀────│   4. Live Engine      │◀────────────────────┘
│  app.py           │     │   live.py / db.py     │
│  • 1-Click Launch │     │   • Threaded Camera   │
│  • Live Calibrator│     │   • Dual-Stage Gate   │
│  • Late / Risk UI │     │   • 4/8 Frame Voting  │
│  • Excel Export   │     │   • EAR Blink Liveness│
└───────────────────┘     └───────────────────────┘
```

---

## ✨ Key Engineering Highlights

* **Leakage-Free Validation:** Uses `StratifiedGroupKFold` grouped strictly by original photo ID so augmented copies never leak across train/test splits; all CV metrics are evaluated exclusively on unaugmented original photos (`~is_aug`).
* **Parallel Incremental Feature Extraction:** `extract.py` applies 6 domain augmentations (mirror, brighter, darker, Gaussian blur, $\pm 10^\circ$ rotation) using `ProcessPoolExecutor` and caches already-processed photos in `embeddings.pkl` for fast incremental enrollment.
* **Unsupervised K-Means Outlier Removal:** Computes per-student centroids ($k=1$) on original embeddings and prunes noisy shots beyond $\mu + 2.5\sigma$ along with all their augmented variants, visualized in a 2D PCA map.
* **Two-Level Out-of-Fold Stacking:** Combines diverse base learners—distance-weighted `kNN`, `RandomForest`, and scaled `MLP`—using group-aware out-of-fold probability stacking ($N \times 128 \rightarrow N \times 3C$) into a `LogisticRegression` meta-learner with column-alignment safety (`full_proba`).
* **Dual-Stage Open-Set Rejection:** Solves closed-set softmax overconfidence on impostors by requiring **both**:
  1. Ensemble confidence $P_{\max} \ge \tau$ (calibrated via Leave-One-Student-Out)
  2. Euclidean distance to the predicted student's 128-d centroid $\Vert{}e - \mu_{\hat{y}}\Vert{}_2 \le 0.52$
* **Real-Time Anti-Spoofing & Temporal Stability:** Runs camera capture in a dedicated background thread (`VideoStream`), confirms identities via $4/8$ sliding-window temporal voting, and defends against printed/phone photo spoofing using **Eye Aspect Ratio (EAR)** blink hysteresis ($\text{EAR} < 0.21 \rightarrow \text{EAR} > 0.25$).
* **Production-Ready Command Center (`app.py`):** One-click live camera launch, real-time probability & distance threshold tuning, in-app student enrollment & retraining, On-Time/Late status calculation, `< 75%` exam-eligibility risk alerts, unknown face alert gallery, and Excel (`.xlsx`) export.

---

## 📊 Benchmark Results (Grouped Cross-Validation)

Evaluated strictly on unaugmented original test photos using `StratifiedGroupKFold`:

| Model | CV Accuracy | Std Dev | Macro-F1 |
| :--- | :---: | :---: | :---: |
| DecisionTree (baseline) | 97.35% | ± 0.84% | 0.9738 |
| kNN (`k=5`, distance-weighted) | **100.00%** | ± 0.00% | **1.0000** |
| RandomForest | **100.00%** | ± 0.00% | **1.0000** |
| MLP (`StandardScaler` + `(128, 64)`) | **100.00%** | ± 0.00% | **1.0000** |
| SoftVoting | **100.00%** | ± 0.00% | **1.0000** |
| **Stacking (Meta: LogisticRegression)** | **100.00%** | **± 0.00%** | **1.0000** |

> **Why 100% is not data leakage:** Embeddings come from `dlib`'s metric-learning ResNet-34 backbone, making well-separated subjects nearly linearly separable in 128-d space. The `+2.65 pp` jump over the `DecisionTree` baseline confirms stronger decision boundaries, while the **Dual-Stage Distance Gate** specifically addresses real-world open-set impostor rejection.

### Evaluation Visuals

| Model Comparison | Stacking Confusion Matrix |
| :---: | :---: |
| ![Model Comparison](reports/model_comparison.png) | ![Confusion Matrix](reports/confusion_matrix.png) |

| Open-Set Threshold Calibration | 2D PCA Cluster & Outlier Map |
| :---: | :---: |
| ![Threshold Calibration](reports/threshold_calibration.png) | ![PCA Clusters](reports/embeddings_pca.png) |

---

## 📁 Project Structure

```text
attendance_system/
├── app.py                # Streamlit AI Command Center (UI, analytics, live controls, Excel export)
├── live.py               # Real-time threaded recognition engine, Dual-Stage gate & EAR liveness
├── train.py              # K-Means cleaning, PCA map, grouped CV, LOSO calibration & model export
├── ensemble.py           # Level-0 learners, OOF Stacking, SoftVoting & full_proba alignment
├── extract.py            # Parallel + cached HOG/ResNet-34 128-d embedding extractor with 6 augs
├── collect.py            # Guided 7-pose webcam enrollment tool with single-face lock
├── db.py                 # SQLite persistence layer (sessions, unique attendance, unknown logs)
├── config.py             # Centralized paths and default hyperparameters
├── get_lfw.py            # Utility to augment dataset with LFW benchmark profiles
├── make_demo_data.py     # Synthetic embedding generator for offline pipeline testing
├── run_demo.sh           # One-click dark-theme Command Center launcher (Linux)
├── requirements.txt      # Python dependencies
└── reports/              # Generated evaluation CSVs and matplotlib figures
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone [https://github.com/Michael-mjk/attendance_system.git](https://github.com/Michael-mjk/attendance_system.git)
cd attendance_system
```

### 2. Install Dependencies

**Linux (Ubuntu / Debian):**
```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Recommended via Miniconda for pre-compiled `dlib`):**
```bash
conda create -n smart_att python=3.11 -y
conda activate smart_att
conda install -c conda-forge dlib opencv -y
pip install face_recognition scikit-learn streamlit openpyxl pandas matplotlib
```

### 3. Launch the AI Command Center

**Linux (One-Click Script):**
```bash
chmod +x run_demo.sh
./run_demo.sh
```

**Cross-Platform:**
```bash
streamlit run app.py --theme.base="dark"
```

---

## 💻 CLI Workflow Reference

You can also run each stage independently from the terminal:

```bash
# 1. Capture guided training photos for a student
python collect.py student_name

# 2. Extract 128-d embeddings (incremental + parallel)
python extract.py

# 3. Full training, grouped CV, Open-Set calibration & report generation
python train.py --folds 3 --max-unknown 4 --max-dist 0.52

#    (Or fast retrain after adding a new student — skips CV/reports)
python train.py --fast --threshold 0.80 --max-dist 0.52

# 4. Run live webcam attendance with EAR blink anti-spoofing
python live.py --course "Machine Learning" --scale 0.75 --liveness

# 5. (Optional) Test the training pipeline without a camera
python make_demo_data.py && python train.py
```

---

## 🛠️ Tech Stack

* **Computer Vision & Biometrics:** `dlib` (HOG + ResNet-34 + 68-point facial landmarks), `face_recognition`, `OpenCV`
* **Machine Learning:** `scikit-learn` (`KMeans`, `PCA`, `StratifiedGroupKFold`, `KNeighborsClassifier`, `RandomForestClassifier`, `MLPClassifier`, `LogisticRegression`)
* **Backend & Reporting:** `SQLite3`, `Pandas`, `OpenPyXL`, `Matplotlib`
* **Interface:** `Streamlit`
