"""Ensemble of 3 course algorithms: kNN, Random Forest, Neural Network (MLP).

Two ways of combining them are trained together:
  * SoftVoting : average of the three probability vectors
  * Stacking   : Logistic Regression (meta-model) on top of the three
Out-of-fold predictions for the meta-model are made with *grouped* folds so that
augmented copies of the same photo never leak between train and validation.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_base_models(seed=42):
    return {
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=15, random_state=seed),
        ),
    }


def full_proba(model, X, classes):
    """predict_proba aligned to the full class list (a fold may miss a class)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    out[:, np.searchsorted(classes, model.classes_)] = p
    return out


class EnsembleModel:
    def __init__(self, mode="stacking", seed=42, inner_folds=3):
        assert mode in ("stacking", "voting")
        self.mode, self.seed, self.inner_folds = mode, seed, inner_folds

    @property
    def final_key(self):
        return "Stacking" if self.mode == "stacking" else "SoftVoting"

    def fit(self, X, y, groups):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self.base_ = make_base_models(self.seed)
        for m in self.base_.values():
            m.fit(X, y)

        oof = np.zeros((len(X), len(self.base_) * len(self.classes_)))
        skf = StratifiedGroupKFold(self.inner_folds, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(X, y, groups):
            cols = []
            for m in make_base_models(self.seed).values():
                m.fit(X[tr], y[tr])
                cols.append(full_proba(m, X[va], self.classes_))
            oof[va] = np.hstack(cols)
        self.meta_ = LogisticRegression(C=1.0, max_iter=2000).fit(oof, y)
        return self

    def predict_all(self, X):
        X = np.asarray(X)
        out = {n: full_proba(m, X, self.classes_) for n, m in self.base_.items()}
        parts = list(out.values())
        out["SoftVoting"] = np.mean(parts, axis=0)
        out["Stacking"] = self.meta_.predict_proba(np.hstack(parts))
        return out

    def predict_proba(self, X):
        return self.predict_all(X)[self.final_key]
