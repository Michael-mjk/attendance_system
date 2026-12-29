# Contributing

This is a personal course project, but issues and pull requests are welcome. The notes below keep changes easy to review.

## Reporting a problem

Open an issue and include:

- what you ran, with the full command line
- what you expected and what happened
- the traceback, if there is one
- your Python version, operating system, and whether the camera path or the training path is involved
- the output of `python -c "import cv2, dlib, face_recognition, sklearn; print(cv2.__version__, dlib.__version__)"`

Screenshots of the camera window or the dashboard help for anything visual.

## Proposing a change

1. Open an issue first for anything larger than a typo, so the design can be agreed before the code.
2. Fork, then branch from `main`: `git checkout -b fix/threshold-slider`.
3. Keep a pull request to one concern. Formatting churn mixed with a behaviour change is hard to review.
4. Say in the description what you changed, why, and how you checked it.

## Ground rules

- **Do not commit data.** `dataset/`, `data/`, `models/` and `unknown_faces/` are git-ignored for a reason: they contain face photos and biometric embeddings. A pull request that adds them will be closed.
- **Keep the pipeline reproducible.** Anything that changes a reported number should say so in the description, and ideally include the regenerated files from `reports/`.
- **Do not weaken validation.** Evaluating on augmented photos, or splitting rows instead of photo groups, produces numbers that do not hold up. See [docs/EVALUATION.md](docs/EVALUATION.md) for why.
- **Keep the three interfaces stable.** `models/ensemble.pkl` (keys `ensemble`, `label_encoder`, `threshold`, `mode`) and the SQLite schema in `db.py` are read by more than one process. A change there needs both sides updated in the same pull request.

## Style

- Python 3.11, standard library plus the packages in `requirements.txt`. Do not add a dependency for something a dozen lines can do.
- Follow the existing layout: module docstring, imports grouped standard library then third party then local, functions with short docstrings where the name is not enough.
- Keep functions small and keep the pipeline stages in their own files. `live.py` should stay readable in one sitting.
- Type hints are welcome on new code, not required on existing code.
- Match the existing comment style: explain the reason for a non-obvious choice, not the mechanics of the line.

## Checks before opening a pull request

There is no test suite yet, so run these by hand:

```bash
python -m compileall -q .
ruff check --select E9,F63,F7,F82 .
python make_demo_data.py && python train.py --folds 3
```

The last command exercises extraction-independent training on synthetic embeddings and should finish with a model package written to `models/`. If your change touches recognition, run a live session and check that a known student is marked and a stranger is not.

Continuous integration runs the compile step and the linter on every push to `main` and every pull request. It deliberately does not install `requirements.txt`, because compiling `dlib` on a hosted runner is slow and flaky.

## Commit messages

Short imperative subject line, then a body when the reason is not obvious:

```text
Add distance gate to the live recognition path

The calibration step already computes centroid distances, but live.py only
checked confidence. Both thresholds now have to pass before a face is marked.
```

## License

By contributing you agree that your contribution is released under the [MIT License](LICENSE).
