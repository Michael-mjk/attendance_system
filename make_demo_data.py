"""SYNTHETIC embeddings, only to test the pipeline without a camera/dlib.
Accuracy numbers on this data mean nothing - use real students for the report."""
import pickle, sys
import numpy as np
import config

n_students = int(sys.argv[1]) if len(sys.argv) > 1 else 12
rng = np.random.default_rng(0)
X, names, groups, is_aug = [], [], [], []
for s in range(n_students):
    name, center = f"student{s:02d}", rng.normal(0, 0.12, 128)
    for i in range(35):
        base = center + rng.normal(0, 0.06, 128)
        X.append(base); names.append(name); groups.append(f"{name}/{i}.jpg"); is_aug.append(False)
        for _ in range(6):
            X.append(base + rng.normal(0, 0.03, 128)); names.append(name)
            groups.append(f"{name}/{i}.jpg"); is_aug.append(True)
pickle.dump({"X": np.array(X, np.float32), "names": names, "groups": groups,
             "is_aug": np.array(is_aug)}, open(config.EMB_FILE, "wb"))
print("demo embeddings saved:", len(X))
