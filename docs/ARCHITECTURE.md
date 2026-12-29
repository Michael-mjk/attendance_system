# Architecture

This document describes how the pieces fit together, what each module owns, and which decisions are load bearing. It describes the code as it is committed on `main`.

## Runtime shape

There are three kinds of process:

| Process | Started by | Lifetime |
| :--- | :--- | :--- |
| `collect.py`, `extract.py`, `train.py`, `get_lfw.py`, `make_demo_data.py` | a terminal, or the dashboard | short, offline |
| `live.py` | a terminal, or the dashboard | one lecture session, own OpenCV window |
| `app.py` | `streamlit run app.py` | long lived, the review surface |

`live.py` and `app.py` never talk to each other directly. They share state through two files: `models/ensemble.pkl` and `data/attendance.db`.

## Data flow

```text
dataset/<student>/*.jpg
        |  collect.py (webcam, 7 poses x 5 photos, single face lock)
        v
data/embeddings.pkl        X (n x 128), names, groups, is_aug
        |  extract.py (parallel, cached, 6 augmentations per photo)
        v
train.py
  1. clean_outliers        drop photo groups far from the student centroid
  2. run_cv                StratifiedGroupKFold, evaluate originals only
  3. unknown_scores        leave-one-student-out confidence scores
  4. pick_threshold        balanced accuracy over a 0.30 to 0.99 grid
  5. final fit             full data, then pickle
        v
models/ensemble.pkl  {ensemble, label_encoder, threshold, mode, summary, open_set}
reports/*.csv, reports/*.png
        |
        v
live.py  ->  data/attendance.db  ->  app.py
```

## Modules

| File | Responsibility | Notable details |
| :--- | :--- | :--- |
| `config.py` | Paths and defaults | Creates `dataset/`, `data/`, `models/`, `reports/`, `unknown_faces/` on import |
| `collect.py` | Guided enrollment | 7 poses, 5 photos each, 0.6 s apart, only when exactly one face is detected |
| `extract.py` | Embedding extraction | `ProcessPoolExecutor` over up to 8 workers, per-photo cache keyed on `student/file` |
| `ensemble.py` | Learners | kNN, Random Forest, MLP, soft voting, out-of-fold stacking, `full_proba` column alignment |
| `train.py` | Pruning, validation, calibration, export | Writes both the model package and every chart |
| `db.py` | Persistence | Schema creation, one mark per student per session, dataframe helpers for the dashboard |
| `live.py` | Real-time recognition | Capture thread, tracking, temporal voting, blink liveness, unknown snapshots |
| `app.py` | Dashboard | Reads the database and `reports/`, launches `live.py`, `collect.py`, `extract.py`, `train.py` as subprocesses |
| `get_lfw.py` | Optional dataset bootstrap | Copies LFW subjects in as `lfw_<name>` |
| `make_demo_data.py` | Camera-free dry run | Synthetic embeddings, useful only for checking that the pipeline runs |

## Enrollment and features

`collect.py` writes plain JPEGs into `dataset/<student_name>/`. The name is normalised with spaces replaced by underscores, and it becomes the class label everywhere downstream.

`extract.py` treats every photo as a group, identified by `"<student>/<filename>"`. For each photo it:

1. Loads the image and downscales it to 600 px width when wider.
2. Detects faces with HOG and keeps the photo only if exactly one face is present.
3. Computes the base 128-d embedding.
4. Computes the same embedding on six variants: horizontal mirror, brightness x1.35, brightness x0.65, 7x7 Gaussian blur, rotation +10 degrees, rotation -10 degrees. Variants that lose the single-face property are skipped.

All seven embeddings share the photo's group id and are tagged `is_aug=True` for the variants. That tag is what keeps augmentation out of the validation set later.

The cache makes re-enrollment cheap: on each run, cached embeddings whose group still exists on disk are reused, and only new photos go through the pool. Deleting a student's folder therefore drops their embeddings on the next run.

## Outlier pruning

`train.py::clean_outliers` fits a single K-Means centroid per student on that student's unaugmented embeddings, measures the distance of each embedding to the centroid, and marks a photo as an outlier when its distance exceeds `mean + 2.5 * std` for that student. A marked photo takes its augmented copies with it, because the group is dropped as a unit. Students with fewer than 8 original photos are skipped, since a centroid from a handful of photos is not meaningful.

The point is to remove blurry frames, accidental photos of a second person and mislabelled shots before they shape the decision boundary.

## Validation

`run_cv` uses `StratifiedGroupKFold` with the photo group as the grouping key, which guarantees that the augmented copies of a validation photo are in the training folds at most, never in the validation fold. Within each fold the validation indices are additionally filtered to `~is_aug`, so accuracy is measured on original photos only.

Six models are scored per fold: the ensemble's four base and combined heads (`kNN`, `RandomForest`, `MLP`, `SoftVoting`, `Stacking`) plus a `DecisionTreeClassifier` baseline. The baseline exists to show that the embedding space, not the model family, carries most of the accuracy. `full_proba` re-expands each probability matrix to the full class list, because a fold can be missing a class that the ensemble has seen.

## Ensemble

Base learners, all with `random_state=42`:

- kNN, `n_neighbors=5`, `weights="distance"`
- Random Forest, 300 trees, all cores
- MLP on `StandardScaler`, hidden layers `(128, 64)`, `alpha=1e-3`, `max_iter=300`, early stopping with `n_iter_no_change=15`

Two combination strategies are trained together:

- **Soft voting** averages the three probability vectors.
- **Stacking** builds an out-of-fold design matrix of shape `n x 3C` (three models times C classes) using an inner `StratifiedGroupKFold` with 3 folds, then fits `LogisticRegression(C=1.0, max_iter=2000)` on it.

`EnsembleModel.predict_all` returns every head at once, so the live path and the evaluation path score identically.

## Open-set calibration

Closed-set accuracy says nothing about a stranger in front of the camera. `unknown_scores` measures that directly: it holds out up to `--max-unknown` students (10 by default, drawn from a seeded permutation), trains an ensemble without each one, and records the maximum predicted probability on the held-out student's unaugmented photos. Those scores are the impostor distribution.

`pick_threshold` sweeps 0.30 to 0.99 in steps of 0.01 and scores each candidate by balanced accuracy, the mean of the share of enrolled confidences accepted and the share of impostor confidences rejected. It then keeps the highest threshold within 0.005 of the best score, which prefers fewer false accepts when the plateau is flat.

`live.py` applies that single number: a face is treated as a known student only when the ensemble's maximum probability reaches the threshold, and the identity additionally has to win the temporal vote described below.

## Live path

`VideoStream` runs `cv2.VideoCapture` on a daemon thread and hands out copies of the latest frame, so a slow frame never stalls the device and the window never shows a stale buffer for long.

For every `--skip`th frame the pipeline:

1. Resizes by `--scale`, converts to RGB, detects faces with HOG.
2. Computes embeddings for the detected boxes and scores them with `predict_all`.
3. Associates each face to a track: the nearest existing track centre within the face width becomes the track, otherwise a new track is created. Tracks idle for 15 frames are dropped.
4. Appends the predicted name to the track's history when the confidence passes the threshold, or `None` when it does not.
5. Resolves identity when one name appears at least 4 times in the 8-frame window.
6. Marks attendance once per student per session. `db.mark_attendance` returns `True` only on the first insert, and the `UNIQUE(session_id, student_id)` constraint makes that safe.
7. Logs an unknown face, with a cropped snapshot, once a track has at least 6 frames of history and at least 5 of them were rejected.

Overlays colour the box by state: green for a confirmed student, amber while verifying, blue for a blink request, red for unknown. Each box also shows the three base models' individual votes, which is useful when the ensemble and a human disagree.

## Liveness

The Eye Aspect Ratio of a 68-point landmark set is

```text
EAR = (|p1 - p5| + |p2 - p4|) / (2 * |p0 - p3|)
```

for the six points of one eye. The tracker records a blink when the ratio falls below 0.21 and then rises above 0.25. Hysteresis on the two thresholds prevents a single noisy frame from counting. With `--liveness`, a student is not marked until their track has blinked, which rejects a printed photo or a phone screen held in front of the camera.

## Persistence

`db.py` creates four tables:

```sql
students(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)
sessions(id INTEGER PRIMARY KEY, course TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT)
attendance(id INTEGER PRIMARY KEY, session_id INTEGER REFERENCES sessions(id),
           student_id INTEGER REFERENCES students(id), timestamp TEXT NOT NULL,
           confidence REAL, model_votes TEXT, UNIQUE(session_id, student_id))
unknown_log(id INTEGER PRIMARY KEY, session_id INTEGER, timestamp TEXT NOT NULL,
            confidence REAL, snapshot TEXT)
```

Timestamps are ISO strings from `datetime.now()`, so they are local time. Confidence is the ensemble probability at the moment of the mark, and `model_votes` records the three base model predictions for auditability. Foreign keys are enforced with `PRAGMA foreign_keys=ON`.

## Dashboard

`app.py` is a single Streamlit script with a sidebar and four tabs.

The sidebar launches the live camera with `subprocess.Popen` (detached, so the dashboard stays responsive) and runs extraction and training with `subprocess.run`, capturing output into an expander. The threshold slider writes the new value back into `models/ensemble.pkl` in place, which the next `live.py` start picks up.

The tabs read from SQLite and from `reports/`. Excel export builds a workbook in memory with two sheets, present and absent, and hands it to `st.download_button`, so nothing is written to disk.

## Design decisions

- **Group-aware validation everywhere.** Augmentation multiplies each photo by seven, and the naive split leaks. Both the outer CV and the inner stacking folds are grouped by photo.
- **Evaluate on originals only.** Augmented copies are training material. Scoring on them inflates accuracy and hides real errors.
- **A single global threshold.** Simpler to explain and to tune in front of a class than per-student thresholds. The cost is that thinly enrolled students are rejected more often.
- **Confidence plus a vote, not confidence alone.** One lucky frame should not mark someone present; four frames out of eight should.
- **Files as the interface.** The model package and the SQLite database are the contract between training, live recognition and the dashboard. Any of the three can be restarted without the others.

## Extension points

- A second gate on the Euclidean distance to the predicted student's centroid would sit naturally next to the confidence check in `live.py`.
- Per-student thresholds would fit into the model package next to `threshold`, with the dashboard reading a dict instead of a float.
- Replacing `face_recognition` with another embedding model only touches `extract.py` and the encoding call in `live.py`.
