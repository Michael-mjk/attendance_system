# Setup

Tested with Python 3.11 on Linux. The same steps work on macOS, and on Windows through conda. The only part that needs a compiler is `dlib`.

## What you need

- Python 3.11 or newer
- A webcam the OpenCV build can open (index 0 by default)
- About 1 GB of disk for the virtual environment, more if you bootstrap the LFW dataset
- A C++ toolchain and `cmake` if `dlib` is not available as a prebuilt package

## Linux (Ubuntu, Debian)

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev
git clone https://github.com/Michael-mjk/attendance_system.git
cd attendance_system
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Building `dlib` takes several minutes on a laptop. `libopenblas-dev` matters: without it the compile still succeeds but embedding extraction is noticeably slower.

## macOS

```bash
brew install cmake
git clone https://github.com/Michael-mjk/attendance_system.git
cd attendance_system
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Apple Silicon the first `dlib` build can take ten minutes or more. If the build fails, install `dlib` from conda-forge in a conda environment and install the rest of the requirements on top.

## Windows

The conda route avoids compiling `dlib`:

```bash
conda create -n smart_att python=3.11 -y
conda activate smart_att
conda install -c conda-forge dlib opencv -y
pip install -r requirements.txt
```

If you prefer pip only, install Visual Studio Build Tools with the C++ workload and `cmake` first, then run `pip install dlib` on its own before the requirements file so a failure is easy to see.

## Check the install

```bash
python -c "import cv2, dlib, face_recognition, sklearn, streamlit, openpyxl; print('ok')"
```

If that prints `ok`, the heavy dependencies are in place.

## First run

```bash
python collect.py ahmed_ali
python extract.py
python train.py
streamlit run app.py
```

1. `collect.py` opens a camera window. Press SPACE to start each of the 7 poses and hold still while 5 photos are captured. Change the lighting or take glasses on and off between students, so the enrolled set covers what the camera will actually see.
2. `extract.py` writes `data/embeddings.pkl`. Running it again only processes new photos.
3. `train.py` prints the fold progress, the model comparison table, the calibrated threshold, and writes `models/ensemble.pkl` plus the files in `reports/`. Calibration needs at least 3 students; with fewer it falls back to `config.DEFAULT_THRESHOLD`.
4. `streamlit run app.py` opens the dashboard. Use the sidebar to launch the camera, retrain, or move the threshold.

On Linux you can also start the dashboard with `./run_demo.sh`, which activates `.venv` and sets the dark theme.

## Enrolling more students later

```bash
python collect.py new_student
python extract.py
python train.py --folds 3 --no-openset     # fast path, keeps the default threshold
python train.py                            # full run when you want a recalibrated threshold
```

The fast path skips cross-validation and calibration, so it is quick but leaves the threshold at `config.DEFAULT_THRESHOLD`. Run the full command when the student list settles.

## Running without a camera

`make_demo_data.py` writes synthetic embeddings so the training pipeline and the dashboard can be exercised on a machine with no webcam:

```bash
python make_demo_data.py
python train.py
```

The accuracy numbers from that data are meaningless; it exists to check that nothing crashes.

## Optional: a larger benchmark

`get_lfw.py` downloads Labeled Faces in the Wild (about 230 MB the first time) and copies subjects with enough photos into `dataset/`:

```bash
python get_lfw.py 30 30 40     # 30 people, at least 30 photos each, at most 40 copied
```

Those subjects appear as `lfw_<name>` classes. The committed benchmark in `reports/` used four of them alongside six enrolled students.

## Troubleshooting

| Symptom | Cause and fix |
| :--- | :--- |
| `dlib` build fails with missing `CMakeLists.txt` or no compiler | Install `cmake` and build tools, or use conda-forge as above |
| `dlib` build runs out of memory | Compile with `CMAKE_BUILD_PARALLEL_LEVEL=1 pip install dlib` |
| `ImportError: libGL.so.1` from OpenCV on a server | `sudo apt-get install -y libgl1 libglib2.0-0`, or use `opencv-python-headless` on machines with no display |
| `Cannot open camera` | The device is in use by another application, or the index is wrong. Try `python live.py --camera 1` |
| `dataset/ is empty - run collect.py first` | `extract.py` found no student folders under `dataset/` |
| `No usable faces found in dataset/` | Every photo failed the single-face check. Recapture with a plain background and one face in frame |
| `Train the model first before launching the camera` in the dashboard | `models/ensemble.pkl` does not exist yet, run `python train.py` |
| Threshold slider does nothing | The model package was trained with `--no-openset`, so `threshold` is the default; run a full `train.py` to calibrate |
| Dashboard shows no reports | `reports/model_comparison.csv` is missing, run a full `python train.py` |
| Camera window opens behind the dashboard | The live window is a separate OpenCV process; use your window manager to raise it, and press `q` there to close the session |

## Uninstalling or resetting

Generated state lives in four places: `dataset/`, `data/`, `models/` and `unknown_faces/`. Deleting `data/` and `models/` resets training and attendance while keeping the enrolled photos. Deleting `dataset/` as well starts from nothing. None of those folders is in version control.
