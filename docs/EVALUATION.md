# Evaluation

This document explains how the numbers in the README were produced, how to reproduce them, and where the method is weak.

## Data

The committed run used 10 identities:

- 6 enrolled students, captured with `collect.py` (7 poses, 5 photos each)
- 4 subjects copied from Labeled Faces in the Wild with `get_lfw.py`, appearing as `lfw_<name>`

That produced 368 unaugmented photos. With the six augmentations per photo the training set is roughly seven times larger, but every augmented copy is tagged and kept out of validation.

## Protocol

**Grouping.** Every photo is a group. `StratifiedGroupKFold` splits on the group id, so the augmented variants of a photo can only ever be in the training folds. Splitting on rows instead would put near-duplicates on both sides of the split and produce accuracy that cannot be reproduced on a new person.

**Scoring on originals.** Within each fold the validation indices are filtered to `~is_aug`. Augmented images are training material; scoring on them measures how well the model memorised the augmentations.

**Pruning before splitting.** `clean_outliers` drops photo groups further than mean + 2.5 sigma from the student's own centroid. Pruning happens once, on the full dataset, before the folds are built. That is convenient but slightly optimistic: the pruning decision has seen every photo. The effect on these numbers is small because the classes are already well separated, but it is a real limitation.

**Models compared.** In each fold, all six candidates are trained on the same training rows and scored on the same validation rows:

| Model | Configuration |
| :--- | :--- |
| Decision Tree (baseline) | `DecisionTreeClassifier`, default depth, `random_state=42` |
| kNN | `n_neighbors=5`, `weights="distance"` |
| Random Forest | 300 trees, `n_jobs=-1` |
| MLP | `StandardScaler`, hidden layers `(128, 64)`, `alpha=1e-3`, early stopping |
| Soft voting | mean of the three probability vectors |
| Stacking | `LogisticRegression(C=1.0, max_iter=2000)` on 3C out-of-fold probabilities |

Fold accuracy is averaged for the table, and the standard deviation is across folds.

## Results

From `reports/model_comparison.csv`:

| Model | CV accuracy | Std dev | Macro F1 |
| :--- | :---: | :---: | :---: |
| Decision Tree (baseline) | 0.9755 | 0.0117 | 0.9751 |
| kNN | 1.0000 | 0.0000 | 1.0000 |
| Random Forest | 1.0000 | 0.0000 | 1.0000 |
| MLP | 1.0000 | 0.0000 | 1.0000 |
| Soft voting | 1.0000 | 0.0000 | 1.0000 |
| Stacking | 1.0000 | 0.0000 | 1.0000 |

`reports/classification_report.csv` shows precision, recall and F1 of 1.0 for every class, with supports between 28 and 63 photos.

**How to read 100%.** It is a closed-set result on 10 identities whose photos were taken in similar conditions. `dlib`'s ResNet-34 backbone was trained with a metric-learning objective, so well-photographed subjects land in tight, well-separated clusters in 128 dimensions, and almost any reasonable classifier separates them. The honest signals in the table are the 2.45 point gap to the Decision Tree and the fact that the three base learners agree. A 100% closed-set score is not evidence that the system will recognise a new student, and it says nothing about impostors. That is what the calibration step is for.

## Open-set calibration

`unknown_scores` simulates a stranger: for each held-out student, an ensemble is trained on the remaining students and scored on the held-out student's unaugmented photos. The maximum class probability on those photos is an impostor confidence. The known distribution comes from the cross-validation confidences of the final ensemble head.

`pick_threshold` sweeps 0.30 to 0.99 in steps of 0.01 and maximises balanced accuracy:

```text
balanced(t) = 0.5 * ( share(known_conf >= t) + share(impostor_conf < t) )
```

Among the thresholds within 0.005 of the best score it keeps the highest one, which favours fewer false accepts at the cost of asking a real student to look at the camera again. The chosen value is printed during training, stored in the model package, shown in the dashboard, and used by `live.py`.

`reports/threshold_calibration.png` overlays the two confidence distributions with the chosen threshold. A wide overlap between them is the signal that enrollment quality, not the threshold, is the thing to improve.

## Reproducing

```bash
python extract.py
python train.py --folds 5 --max-unknown 10
```

Everything in `reports/` is regenerated. The run is seeded (`random_state=42` in the splitters, models and the permutation that picks held-out students), so folds and threshold selection repeat on the same data. The exact accuracy can still move if the installed versions of scikit-learn, numpy or dlib differ.

Smaller runs for a quick check:

```bash
python train.py --folds 3 --max-unknown 4 --no-openset
```

## Threats to validity

- **Small, friendly dataset.** 10 identities in consistent lighting is far from a lecture hall. Accuracy will drop with more students, worse cameras and varied lighting.
- **LFW is not the target domain.** Those subjects are celebrity portraits, well lit and front facing, which makes them easier than real students.
- **Pruning sees all data.** As noted above, outlier removal is not nested inside the folds.
- **A single threshold for everyone.** The calibration optimises one global operating point, so students with fewer or worse photos are systematically more likely to be rejected.
- **No test for liveness or tracking.** The blink check and the 4-of-8 vote are design choices, not measured ones. Their false accept and false reject rates are unknown.
- **No automated regression tests.** `train.py` and the committed reports are the check that the pipeline still works.

The roadmap in [ROADMAP.md](ROADMAP.md) lists what would strengthen these.
