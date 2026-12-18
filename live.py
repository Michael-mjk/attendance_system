"""Live attendance. Usage: python live.py --course "Machine Learning" [--liveness] [--camera 0]

Threaded camera stream -> HOG face detect -> embedding -> ensemble -> per-face tracker.
A student is marked once per session after being recognised in >= CONFIRM of the last
WINDOW processed frames. Faces below the calibrated threshold are 'unknown' and logged.
"""
import argparse, pickle, threading, time
from collections import deque

import cv2
import numpy as np
import face_recognition

import config, db
from ensemble import EnsembleModel  # noqa: F401  (needed to unpickle)

WINDOW, CONFIRM = 8, 4
EAR_CLOSED, EAR_OPEN = 0.21, 0.25


class VideoStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.frame, self.stopped, self.lock = None, False, threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stopped:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        time.sleep(0.1)
        self.cap.release()


def ear(eye):
    p = np.array(eye, dtype=float)
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]) + 1e-6)


class Track:
    _n = 0

    def __init__(self, center, size, frame_i):
        Track._n += 1
        self.id, self.center, self.size, self.last = Track._n, center, size, frame_i
        self.hist = deque(maxlen=WINDOW)
        self.closed = self.blinked = self.unknown_logged = False
        self.name, self.conf, self.votes = None, 0.0, ""

    def identity(self):
        names = [n for n in self.hist if n]
        if names:
            top = max(set(names), key=names.count)
            if names.count(top) >= CONFIRM:
                return top
        return None


def associate(tracks, center, size, frame_i):
    best, bd = None, size
    for t in tracks:
        d = np.hypot(*(np.array(t.center) - np.array(center)))
        if d < bd:
            best, bd = t, d
    if best is None:
        best = Track(center, size, frame_i)
        tracks.append(best)
    best.center, best.size, best.last = center, size, frame_i
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default="Machine Learning")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--skip", type=int, default=2, help="process every Nth frame")
    ap.add_argument("--liveness", action="store_true", help="require a blink before marking")
    a = ap.parse_args()

    pkg = pickle.load(open(config.MODEL_FILE, "rb"))
    ens, le, thr = pkg["ensemble"], pkg["label_encoder"], pkg["threshold"]
    names = le.classes_
    print(f"model={pkg['mode']} threshold={thr:.2f} students={len(names)}")

    db.init(); db.sync_students(names)
    session = db.start_session(a.course)
    stream, tracks, marked, banners = VideoStream(a.camera), [], set(), []
    frame_i, last_t, fps = 0, time.time(), 0.0
    view_boxes = []
    try:
        while True:
            frame = stream.read()
            if frame is None:
                time.sleep(0.01); continue
            frame_i += 1
            if frame_i % a.skip == 0:
                small = cv2.resize(frame, (0, 0), fx=a.scale, fy=a.scale)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                locs = face_recognition.face_locations(rgb, model="hog")
                view_boxes = []
                if locs:
                    encs = face_recognition.face_encodings(rgb, locs)
                    allp = ens.predict_all(np.array(encs))
                    final = allp[ens.final_key]
                    lms = face_recognition.face_landmarks(rgb, locs) if a.liveness else [None] * len(locs)
                    for i, (t, r, b, l) in enumerate(locs):
                        tr = associate(tracks, ((l + r) / 2, (t + b) / 2), (r - l), frame_i)
                        k = int(final[i].argmax()); conf = float(final[i][k])
                        tr.conf = conf
                        tr.hist.append(names[k] if conf >= thr else None)
                        tr.votes = ",".join(f"{n}:{names[int(allp[n][i].argmax())]}"
                                            for n in ("kNN", "RandomForest", "MLP"))
                        if lms[i]:
                            e = (ear(lms[i]["left_eye"]) + ear(lms[i]["right_eye"])) / 2
                            if e < EAR_CLOSED: tr.closed = True
                            elif e > EAR_OPEN and tr.closed: tr.blinked, tr.closed = True, False
                        who = tr.identity()
                        state = "pending"
                        if who:
                            if a.liveness and not tr.blinked:
                                state = "blink"
                            else:
                                state = "ok"
                                if who not in marked:
                                    if db.mark_attendance(session, who, conf, tr.votes):
                                        print(f"[+] {who} marked present ({conf:.2f})")
                                    marked.add(who); banners.append((who, time.time()))
                        elif len(tr.hist) >= 6 and list(tr.hist).count(None) >= 5:
                            state = "unknown"
                            if not tr.unknown_logged:
                                snap = config.UNKNOWN_DIR / f"{int(time.time())}_{tr.id}.jpg"
                                s = 1 / a.scale
                                cv2.imwrite(str(snap), frame[max(int(t*s),0):int(b*s), max(int(l*s),0):int(r*s)])
                                db.log_unknown(session, conf, snap); tr.unknown_logged = True
                        tr.name = who
                        view_boxes.append((int(l/a.scale), int(t/a.scale), int(r/a.scale), int(b/a.scale), tr, state))
                tracks = [t for t in tracks if frame_i - t.last < 15]

            colors = {"ok": (0, 200, 0), "pending": (0, 200, 255), "blink": (255, 200, 0), "unknown": (0, 0, 255)}
            for (l, t, r, b, tr, st) in view_boxes:
                label = {"ok": f"{tr.name} {tr.conf:.2f}", "pending": "verifying...",
                         "blink": f"{tr.name}: please BLINK", "unknown": "UNKNOWN"}[st]
                cv2.rectangle(frame, (l, t), (r, b), colors[st], 2)
                cv2.putText(frame, label, (l, t - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[st], 2)
                cv2.putText(frame, tr.votes, (l, b + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3); last_t = now
            cv2.putText(frame, f"{a.course} | session {session} | present {len(marked)} | {fps:.0f} fps",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for j, (who, ts) in enumerate([x for x in banners if time.time() - x[1] < 3][-3:]):
                cv2.putText(frame, f"Marked: {who}", (10, 52 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Smart Attendance (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.stop(); cv2.destroyAllWindows(); db.end_session(session)
        print(f"Session {session} closed. Present: {len(marked)}")


if __name__ == "__main__":
    main()
