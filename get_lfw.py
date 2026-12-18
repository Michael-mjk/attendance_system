"""Download LFW and copy people with enough photos into dataset/ as lfw_<name>.
Usage: python get_lfw.py [num_people=30] [min_photos=30] [max_photos_per_person=40]"""
import random, shutil, sys
from pathlib import Path
from sklearn.datasets import fetch_lfw_people, get_data_home
import config

NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 30
MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 30
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 40

print("Downloading LFW (~230 MB the first time)...")
data = fetch_lfw_people(min_faces_per_person=MIN, resize=0.2)
root = next(Path(get_data_home()).rglob("lfw_funneled"))
names = [n.replace(" ", "_") for n in data.target_names]
names.sort(key=lambda n: -len(list((root / n).glob("*.jpg"))))
random.seed(0)
for n in names[:NUM]:
    files = sorted((root / n).glob("*.jpg"))
    out = config.DATASET_DIR / f"lfw_{n}"
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(random.sample(files, min(CAP, len(files)))):
        shutil.copy(f, out / f"{i}.jpg")
print(f"Added {min(NUM, len(names))} people to {config.DATASET_DIR}")
