# Smart Attendance — Machine Learning & Pattern Recognition

Face-recognition attendance over a live camera stream.
Algorithms from the course: **kNN, Random Forest, Neural Network (MLP)** combined in an
**Ensemble** (Soft Voting + Stacking with Logistic Regression); Decision Tree = baseline;
**K-Means** = dataset cleaning. Attendance is stored in **SQLite**.

## Install
```bash
pip install -r requirements.txt
```
(Windows: if `face_recognition` fails on dlib, run `pip install cmake` first, or `pip install dlib-bin`.)

## Run (in order)
```bash
python collect.py ahmed                 # per student: 35 guided photos (repeat in another day / lighting)
python extract.py                       # embeddings + 6 augmentations per photo
python train.py --folds 5               # cleaning, CV, ensemble, threshold, reports/
python live.py --course "ML" --liveness # live attendance (q to quit); drop --liveness to disable blink check
streamlit run app.py                    # dashboard + Excel export
```
No camera yet? `python make_demo_data.py` makes **synthetic** embeddings to test the pipeline
(numbers on it are meaningless — never put them in the report).

## Pipeline
Camera thread -> HOG detect -> 128-d embedding -> kNN + RF + MLP -> Soft Voting / Stacking
-> threshold (Unknown) -> per-face tracker (confirm in 4 of last 8 frames, optional blink) -> DB (once per session).

## What makes the evaluation rigorous
- Each photo gets 6 augmented copies (mirror, bright, dark, blur, ±10° rotation) = ~7x data.
- Cross-validation splits **by source photo** (StratifiedGroupKFold) and tests on **original photos only**,
  so augmented copies never leak into the test set. Same grouping is used inside the stacking meta-model.
- K-Means (k=1 centroid) per student removes mislabelled / bad photos before training.
- Unknown threshold is calibrated with **leave-one-student-out** (train without a student, see how confident
  the model is on them) -> `reports/threshold_calibration.png`.
- Outputs in `reports/`: model_comparison.csv/png, confusion_matrix.png, classification_report.csv.

## Limits (say them in the report)
- Blink check stops a printed photo, not a replayed video. Real anti-spoofing needs depth/IR or a trained model.
- Quality depends on the photos: 30+ per student, different lighting/angles, at least 8–10 students.
