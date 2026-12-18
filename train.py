"""Train + evaluate. Usage: python train.py [--folds 5] [--mode stacking|voting] [--max-unknown 10]

Steps: K-Means cleaning -> grouped cross-validation of 6 models -> open-set threshold
calibration (leave-one-student-out) -> final ensemble fit -> reports/ + models/ensemble.pkl
"""
import argparse, pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

import config
from ensemble import EnsembleModel, full_proba

ORDER = ["DecisionTree (baseline)", "kNN", "RandomForest", "MLP", "SoftVoting", "Stacking"]


def clean_outliers(X, names, groups, is_aug, z=2.5):
    """K-Means (k=1 -> centroid) per student: drop photos whose embedding is far from the
    student's centroid (blurry shots, wrong person, mislabelled). Drops the whole photo group."""
    names, groups = np.array(names), np.array(groups)
    bad = set()
    for n in np.unique(names):
        idx = np.where((names == n) & ~is_aug)[0]
        if len(idx) < 8:
            continue
        km = KMeans(n_clusters=1, n_init=3, random_state=0).fit(X[idx])
        d = np.linalg.norm(X[idx] - km.cluster_centers_[0], axis=1)
        bad.update(groups[idx[d > d.mean() + z * d.std()]])
    keep = ~np.isin(groups, list(bad))
    print(f"[clean] removed {len(bad)} outlier photos ({(~keep).sum()} embeddings)")
    return keep, len(bad)


def run_cv(X, y, g, is_aug, mode, folds, seed=42):
    skf = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    store = defaultdict(lambda: {"y": [], "pred": [], "conf": [], "fold_acc": []})
    for k, (tr, te) in enumerate(skf.split(X, y, g), 1):
        te = te[~is_aug[te]]                    # evaluate on original photos only
        print(f"[cv] fold {k}/{folds}: train={len(tr)} test={len(te)}")
        ens = EnsembleModel(mode).fit(X[tr], y[tr], g[tr])
        probs = ens.predict_all(X[te])
        dt = DecisionTreeClassifier(random_state=seed).fit(X[tr], y[tr])
        probs["DecisionTree (baseline)"] = full_proba(dt, X[te], ens.classes_)
        for name, p in probs.items():
            pred = ens.classes_[p.argmax(1)]
            s = store[name]
            s["y"] += list(y[te]); s["pred"] += list(pred); s["conf"] += list(p.max(1))
            s["fold_acc"].append(accuracy_score(y[te], pred))
    return store


def unknown_scores(X, y, g, is_aug, mode, max_students, seed=42):
    """Leave-one-student-out: train without student s, record confidence on s's photos."""
    rng = np.random.default_rng(seed)
    students = rng.permutation(np.unique(y))[:max_students]
    scores = []
    for i, s in enumerate(students, 1):
        print(f"[open-set] holding out student {i}/{len(students)}")
        tr, te = y != s, (y == s) & ~is_aug
        scores.append(EnsembleModel(mode).fit(X[tr], y[tr], g[tr]).predict_proba(X[te]).max(1))
    return np.concatenate(scores)


def pick_threshold(known, unknown):
    grid = np.arange(0.30, 0.991, 0.01)
    bal = np.array([0.5 * ((known >= t).mean() + (unknown < t).mean()) for t in grid])
    ok = grid[bal >= bal.max() - 0.005]
    t = float(ok.max())                          # prefer fewer false accepts
    i = int(np.argmin(abs(grid - t)))
    return t, float((known >= t).mean()), float((unknown < t).mean()), bal[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--mode", default="stacking", choices=["stacking", "voting"])
    ap.add_argument("--max-unknown", type=int, default=10)
    ap.add_argument("--no-openset", action="store_true")
    a = ap.parse_args()

    d = pickle.load(open(config.EMB_FILE, "rb"))
    X, names, groups, is_aug = d["X"], d["names"], d["groups"], d["is_aug"]
    keep, n_removed = clean_outliers(X, names, groups, is_aug)
    X, is_aug = X[keep], is_aug[keep]
    names, groups = np.array(names)[keep], np.array(groups)[keep]

    le = LabelEncoder(); y = le.fit_transform(names)
    g = LabelEncoder().fit_transform(groups)
    n_orig = int((~is_aug).sum())
    print(f"[data] {len(le.classes_)} students, {n_orig} original photos, {len(X)} embeddings incl. augmentation")

    store = run_cv(X, y, g, is_aug, a.mode, a.folds)

    rows = []
    for name in ORDER:
        s = store[name]
        rows.append({"model": name, "accuracy": np.mean(s["fold_acc"]), "acc_std": np.std(s["fold_acc"]),
                     "macro_f1": f1_score(s["y"], s["pred"], average="macro")})
    df = pd.DataFrame(rows)
    df.to_csv(config.REPORT_DIR / "model_comparison.csv", index=False)
    print("\n" + df.round(4).to_string(index=False) + "\n")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(df["model"], df["accuracy"], yerr=df["acc_std"], capsize=4,
           color=["#999", "#4C78A8", "#59A14F", "#F28E2B", "#B07AA1", "#E15759"])
    ax.set_ylim(max(0, df["accuracy"].min() - 0.1), 1.005); ax.set_ylabel("CV accuracy")
    ax.set_title("Model comparison (grouped cross-validation)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    final = EnsembleModel(a.mode).final_key
    s = store[final]
    cm = confusion_matrix(s["y"], s["pred"], labels=range(len(le.classes_)))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues"); fig.colorbar(im)
    ax.set_xticks(range(len(le.classes_))); ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=7); ax.set_yticklabels(le.classes_, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - {final}")
    fig.tight_layout(); fig.savefig(config.REPORT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)
    rep = classification_report(s["y"], s["pred"], labels=range(len(le.classes_)),
                                target_names=le.classes_, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(config.REPORT_DIR / "classification_report.csv")

    thr, tpr, tnr, bal = config.DEFAULT_THRESHOLD, None, None, None
    if not a.no_openset and len(le.classes_) >= 3:
        unk = unknown_scores(X, y, g, is_aug, a.mode, a.max_unknown)
        known = np.array(s["conf"])
        thr, tpr, tnr, bal = pick_threshold(known, unk)
        print(f"[open-set] threshold={thr:.2f}  known accepted={tpr:.1%}  unknown rejected={tnr:.1%}")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(known, bins=30, alpha=.7, label="enrolled students")
        ax.hist(unk, bins=30, alpha=.7, label="unknown persons")
        ax.axvline(thr, color="k", ls="--", label=f"threshold {thr:.2f}")
        ax.set_xlabel("max ensemble probability"); ax.legend(); fig.tight_layout()
        fig.savefig(config.REPORT_DIR / "threshold_calibration.png", dpi=150); plt.close(fig)

    ens = EnsembleModel(a.mode).fit(X, y, g)
    pickle.dump({"ensemble": ens, "label_encoder": le, "threshold": thr, "mode": a.mode,
                 "summary": df.to_dict("records"),
                 "open_set": {"known_accept": tpr, "unknown_reject": tnr}},
                open(config.MODEL_FILE, "wb"))
    print(f"[done] model -> {config.MODEL_FILE}\n       reports -> {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
