# Roadmap and known limitations

This is a working prototype for a single classroom machine. The list below is what it does not do yet, in rough order of how much difference each item would make.

## Limitations

**Recognition**
- One global confidence threshold for every student. A thinly enrolled student is rejected more often than a well enrolled one.
- The open-set decision uses the ensemble confidence alone. Nothing measures how far a face sits from the predicted student's centroid, which is what would catch a confidently wrong match.
- Enrollment is one photo session per student. There is no way to add photos to an existing student without repeating the whole capture flow.
- No handling of identical twins, heavy occlusion (masks, hands), or a student looking away from the camera.

**Operation**
- One camera per process, one session at a time. Two lectures cannot run concurrently.
- `live.py` needs a desktop session with a window; there is no headless mode or video-file input.
- Attendance timestamps are local time with no timezone recorded, which matters if the database moves between machines.
- No on-time or late policy. A session records presence, and any lateness rule is applied by hand afterwards.

**Engineering**
- No automated tests, no coverage, no fixtures. The reports in `reports/` are the regression check.
- Dependencies are unpinned, so a fresh install can pick up versions that change the numbers.
- `app.py` launches training with `subprocess.run` inside a Streamlit rerun. A long run blocks the page.
- Logging is `print` to stdout.

**Data handling**
- No consent record, retention policy or deletion tooling. Removing a student is a manual sequence: delete the folder, delete the database row, retrain.
- Unknown-face snapshots are stored without any automatic expiry.

## Planned work

1. **Add a distance gate to recognition.** `clean_outliers` already fits a centroid per student, so recording the distance distribution next to the confidence threshold and requiring both in `live.py` is a small change with a clear gain against impostors.
2. **Tests.** Unit tests for `full_proba`, `clean_outliers`, `pick_threshold` and `mark_attendance`; a smoke test that runs `make_demo_data.py` then `train.py` on synthetic embeddings.
3. **Pin dependencies.** A `requirements.lock` produced from a known-good environment, plus the Python and library versions recorded in the model package.
4. **Per-student thresholds.** Calibrate per student with a fallback to the global value, and surface the weakest enrolled students in the dashboard.
5. **Attendance policy.** A configurable late window per session, with on-time, late and absent reported separately and exported to Excel.
6. **Deletion tooling.** One dashboard action that removes a student's photos, embeddings, attendance rows and unknown snapshots.
7. **Headless input.** Accept a video file or an RTSP stream in `live.py` so the system can run on a small server.
8. **Packaging.** A `pyproject.toml` with console entry points, so the toolchain installs as a command instead of a set of scripts.

## Not planned

- Multi-camera or multi-room deployments.
- A hosted service. The design assumption is that biometric data does not leave the machine running it.
- Anti-spoofing beyond the blink check, such as depth or texture analysis.
