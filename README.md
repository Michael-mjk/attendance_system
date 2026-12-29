# Smart Attendance System

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-capture-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/SQLite-ledger-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An open-set face recognition attendance system for a single classroom machine. Students are enrolled from a webcam in a guided pose session, the photos are converted to 128-d face embeddings, and a stacking ensemble of kNN, Random Forest and a neural network recognises faces in a live camera feed. A calibrated confidence threshold and a sliding-window vote decide when a student is marked present, and an eye-blink check rejects printed photos and phone screens. Everything is stored locally in SQLite and reviewed in a Streamlit dashboard.

**Contents:** [Pipeline](#pipeline) · [Features](#features) · [Benchmark](#benchmark) · [Quickstart](#quickstart) · [Usage](#usage) · [Configuration](#configuration) · [Project structure](#project-structure) · [Data and privacy](#data-and-privacy) · [Documentation](#documentation) · [Limitations](#limitations) · [License](#license)

## Pipeline

```text
       OFFLINE: run again only when students are added or removed

  +--------------+     +---------------+     +--------------------+
  | collect.py   | --> | extract.py    | --> | train.py           |
  | 7 poses x 5  |     | 128-d vectors |     | pruning, grouped   |
  | one face     |     | + 6 variants  |     | CV, calibration    |
  +--------------+     +---------------+     +---------+----------+
                                                      |
                                    models/ensemble.pkl
                                                      |
       ONLINE: one run per lecture                   v
  +----------------------------+          +-------------------------+
  | live.py                    | -------> | data/attendance.db      |
  | threaded camera, votes,    |          | SQLite: sessions,       |
  | blink liveness             |          | attendance, unknowns    |
  +----------------------------+          +------------+------------+
                                                       |
                                                       v
                                          +-------------------------+
                                          | app.py (Streamlit)      |
                                          | dashboard + Excel       |
                                          +-------------------------+
```

## Features

**Enrollment**
- Guided capture of 7 poses with 5 photos each, and a lock that only fires when exactly one face is in frame (`collect.py`).
- Parallel embedding extraction over all CPU cores with a per-photo cache, so adding one student re-processes only that student (`extract.py`).
- Six augmentations per photo (mirror, brighter, darker, blur, rotate +10 degrees, rotate -10 degrees), all tagged with the original photo so they can be kept out of validation splits.

**Training**
- Per-student centroid pruning: embeddings further than mean + 2.5 sigma from the student's own centroid are dropped, together with their augmented copies (`train.py`).
- Grouped cross-validation with `StratifiedGroupKFold` keyed on the source photo, evaluated only on unaugmented photos, so augmented copies never leak across folds.
- Six models compared in one run: Decision Tree baseline, kNN, Random Forest, MLP, soft voting and out-of-fold stacking with a logistic regression meta-model.
- Open-set threshold calibration by leave-one-student-out: the threshold is chosen on the balanced accuracy of accepting enrolled students and rejecting held-out ones, preferring the stricter end of the plateau.

**Live recognition**
- Camera capture on a background thread so frame processing never blocks the device (`live.py`).
- Detection at a reduced scale, with boxes mapped back to the full frame.
- Faces associated to short-lived tracks by nearest centre; an identity needs 4 of the last 8 processed frames before a student is marked, and each student is marked at most once per session.
- Unknown faces are logged with a cropped snapshot after 6 frames with at least 5 rejections.
- Blink liveness using the Eye Aspect Ratio with hysteresis (closed below 0.21, open above 0.25), so a still photo cannot satisfy the check.

**Dashboard** (`app.py`)
- One-click camera launch with course, camera index, scale and liveness settings.
- Per-session attendance table, absent list, attendance rate and unknown-detection count, exported to a two-sheet Excel workbook.
- Attendance rate per student and attendance trend per session.
- Gallery of the most recent unknown-face alerts with confidence values.
- Model comparison table and the three evaluation charts written by `train.py`.
- Live threshold slider that rewrites the threshold inside `models/ensemble.pkl`.

## Benchmark

Numbers from the committed run in `reports/`, on 10 identities (6 enrolled students plus 4 LFW subjects) and 368 unaugmented test photos:

| Model | CV accuracy | Std dev | Macro F1 |
| :--- | :---: | :---: | :---: |
| Decision Tree (baseline) | 97.55% | +/- 1.17% | 0.9751 |
| kNN (`k=5`, distance weighted) | 100.00% | +/- 0.00% | 1.0000 |
| Random Forest (300 trees) | 100.00% | +/- 0.00% | 1.0000 |
| MLP (128, 64) | 100.00% | +/- 0.00% | 1.0000 |
| Soft voting | 100.00% | +/- 0.00% | 1.0000 |
| Stacking (logistic regression meta) | 100.00% | +/- 0.00% | 1.0000 |

| Model comparison | Confusion matrix |
| :---: | :---: |
| ![Model comparison](reports/model_comparison.png) | ![Confusion matrix](reports/confusion_matrix.png) |

| Open-set threshold calibration |
| :---: |
| ![Threshold calibration](reports/threshold_calibration.png) |

The closed-set accuracy of 100% is a property of the embedding space, not a leaked split: dlib's ResNet-34 backbone already separates a handful of well-photographed subjects almost linearly in 128 dimensions, and the test photos are unseen originals from the same people. The useful signal in the table is the gap to the Decision Tree baseline (2.45 percentage points) and the separation between enrolled and held-out students in the calibration chart. Open-set behaviour on real strangers is measured by the calibration step, not by closed-set accuracy. See [docs/EVALUATION.md](docs/EVALUATION.md) for the full protocol and its threats to validity.

## Quickstart

Requirements: Python 3.11 or newer, a webcam, and a C++ toolchain for `dlib`.

```bash
git clone https://github.com/Michael-mjk/attendance_system.git
cd attendance_system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Ubuntu or Debian install the build tools first:

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev
```

On Windows, install `dlib` and `opencv` from conda-forge before the requirements file, which avoids compiling `dlib` locally:

```bash
conda create -n smart_att python=3.11 -y
conda activate smart_att
conda install -c conda-forge dlib opencv -y
pip install -r requirements.txt
```

Then enroll at least one student, train, and open the dashboard:

```bash
python collect.py ahmed_ali     # guided capture, SPACE to start each pose
python extract.py               # embeddings for every photo in dataset/
python train.py                 # grouped CV, calibration, reports, models/ensemble.pkl
streamlit run app.py            # dashboard, launches live.py from the sidebar
```

Detailed platform notes and the common build errors are in [docs/SETUP.md](docs/SETUP.md).

## Usage

Every stage runs on its own, and the dashboard can start the ones that matter during a lecture.

| Stage | Command | What it does |
| :--- | :--- | :--- |
| Enroll | `python collect.py <name>` | Captures 7 poses x 5 photos into `dataset/<name>/` |
| Extract | `python extract.py` | Builds `data/embeddings.pkl`, reusing cached photos |
| Train | `python train.py --folds 5` | Prunes outliers, runs grouped CV, calibrates the threshold, writes `models/ensemble.pkl` and `reports/` |
| Train, quick | `python train.py --folds 3 --no-openset` | Faster retrain for a new student, keeps `config.DEFAULT_THRESHOLD` |
| Live | `python live.py --course "Machine Learning" --liveness` | Camera window, marks attendance, logs unknowns |
| Dashboard | `streamlit run app.py` | Sessions, analytics, alerts, model performance, Excel export |
| Bootstrap data | `python get_lfw.py 30 30 40` | Copies LFW subjects into `dataset/` for a larger benchmark |
| Dry run | `python make_demo_data.py` | Synthetic embeddings, to exercise the pipeline without a camera |

Live recognition options:

```bash
python live.py --course "Machine Learning" --camera 0 --scale 0.5 --skip 2 --liveness
```

`--skip` processes every Nth frame, which trades latency for CPU. `--liveness` requires a blink before a face is accepted. Press `q` in the camera window to close the session, then refresh the dashboard.

## Configuration

`config.py` holds the paths and the default threshold:

| Name | Default | Meaning |
| :--- | :--- | :--- |
| `DATASET_DIR`, `DATA_DIR`, `MODEL_DIR`, `REPORT_DIR`, `UNKNOWN_DIR` | under the repo root | Created on import if missing |
| `EMB_FILE` | `data/embeddings.pkl` | Cached embeddings and their metadata |
| `MODEL_FILE` | `models/ensemble.pkl` | Ensemble, label encoder, threshold, mode |
| `DB_FILE` | `data/attendance.db` | SQLite ledger |
| `DEFAULT_THRESHOLD` | `0.60` | Used only when calibration is skipped |

## Project structure

```text
attendance_system/
├── app.py                    Streamlit dashboard
├── live.py                   Live recognition, tracking, votes, blink liveness
├── train.py                  Outlier pruning, grouped CV, calibration, reports
├── ensemble.py               Base learners, soft voting, out-of-fold stacking
├── extract.py                Parallel, cached 128-d embedding extraction
├── collect.py                Guided webcam enrollment
├── db.py                     SQLite schema and queries
├── config.py                 Paths and defaults
├── get_lfw.py                Optional LFW bootstrap for the dataset
├── make_demo_data.py         Synthetic embeddings for a camera-free dry run
├── run_demo.sh               Launcher for the dashboard on Linux
├── requirements.txt          Python dependencies
├── reports/                  Evaluation output from the committed run
├── docs/                     Setup, architecture, evaluation, roadmap
└── .github/workflows/ci.yml  Compile and lint check
```

Generated data (`dataset/`, `data/`, `models/`, `unknown_faces/`) stays out of version control. The charts and CSV files in `reports/` are committed as the reference run.

## Data and privacy

This system processes biometric data. Face photos, embeddings, snapshots of unrecognised people and attendance records stay on the machine that runs it: there is no upload, no external service and no telemetry. A few practical points:

- Enroll only people who agreed to it, and tell them what the photos are for and how long they are kept.
- `dataset/`, `data/`, `models/` and `unknown_faces/` are git-ignored. Do not commit them, and do not publish a fork with them included.
- Delete a student by removing `dataset/<name>/`, deleting their row from `students` and retraining.
- The unknown-face gallery is the most sensitive output. Clear `unknown_faces/` and the `unknown_log` table when a term ends.

## Documentation

- [docs/SETUP.md](docs/SETUP.md): installation on Linux, macOS and Windows, first run, troubleshooting.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, data flow, algorithms, database schema, design decisions.
- [docs/EVALUATION.md](docs/EVALUATION.md): validation protocol, open-set calibration, results, threats to validity.
- [docs/ROADMAP.md](docs/ROADMAP.md): known limitations and planned work.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to report a problem or propose a change.

## Limitations

- One camera, one classroom, one process. There is no server, no multi-camera support and no concurrent session handling.
- Recognition quality depends on enrollment: 35 photos per student in varied lighting, with glasses on and off, matters more than any hyperparameter.
- The threshold is a single global value for all students. Students photographed less carefully get rejected more often.
- There are no automated tests yet; `train.py` and the reports are the regression check.

## License

Released under the [MIT License](LICENSE).

Built by [Michael Ayed](https://github.com/Michael-mjk).
