"""Fast incremental embeddings extractor (parallel + cached)."""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import face_recognition
import config


def rotate(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def aug_variants(img):
    yield img[:, ::-1].copy()                                              # mirror
    yield np.clip(img.astype(np.float32) * 1.35, 0, 255).astype(np.uint8)  # brighter
    yield np.clip(img.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)  # darker
    yield cv2.GaussianBlur(img, (7, 7), 0)                                 # blur
    yield rotate(img, 10)
    yield rotate(img, -10)


def embed(img):
    locs = face_recognition.face_locations(img, model="hog")
    if len(locs) != 1:
        return None
    return face_recognition.face_encodings(img, locs)[0]


def process_one(task):
    student_name, img_path, group_id = task
    img = face_recognition.load_image_file(img_path)
    if img.shape[1] > 600:
        s = 600 / img.shape[1]
        img = cv2.resize(img, (0, 0), fx=s, fy=s)
    base = embed(img)
    if base is None:
        return None
    rows = [(base, student_name, group_id, False)]
    for v in aug_variants(img):
        e = embed(v)
        if e is not None:
            rows.append((e, student_name, group_id, True))
    return rows


def main():
    students = sorted(p for p in config.DATASET_DIR.iterdir() if p.is_dir())
    if not students:
        raise SystemExit("dataset/ is empty - run collect.py first")

    all_tasks = []
    valid_groups = set()
    for sdir in students:
        for f in sorted(sdir.glob("*.jpg")) + sorted(sdir.glob("*.png")):
            gid = f"{sdir.name}/{f.name}"
            valid_groups.add(gid)
            all_tasks.append((sdir.name, str(f), gid))

    X, names, groups, is_aug = [], [], [], []
    cached_groups = set()
    if config.EMB_FILE.exists():
        old = pickle.load(open(config.EMB_FILE, "rb"))
        for x, n, g, a in zip(old["X"], old["names"], old["groups"], old["is_aug"]):
            if g in valid_groups:
                X.append(x)
                names.append(n)
                groups.append(g)
                is_aug.append(bool(a))
                cached_groups.add(g)

    todo = [t for t in all_tasks if t[2] not in cached_groups]
    print(f"[extract] cached photos: {len(cached_groups)} | new photos to process: {len(todo)}")

    if todo:
        workers = min(os.cpu_count() or 4, 8)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for rows in ex.map(process_one, todo):
                if rows:
                    for e, n, g, a in rows:
                        X.append(e); names.append(n); groups.append(g); is_aug.append(a)

    if not X:
        raise SystemExit("No usable faces found in dataset/")

    pickle.dump(
        {"X": np.array(X, dtype=np.float32), "names": names, "groups": groups,
         "is_aug": np.array(is_aug)},
        open(config.EMB_FILE, "wb"),
    )
    print(f"Saved {len(X)} embeddings ({len(set(names))} students) -> {config.EMB_FILE}")


if __name__ == "__main__":
    main()
