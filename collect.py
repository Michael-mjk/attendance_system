"""Guided data collection. Usage:  python collect.py ahmed

For each pose press SPACE; the script then auto-captures PER_POSE photos
(only when exactly one face is visible). Change lighting/glasses between sessions.
"""
import sys, time
import cv2
import face_recognition
import config

POSES = [
    "Look straight at the camera", "Turn head slightly LEFT", "Turn head slightly RIGHT",
    "Look slightly UP", "Look slightly DOWN", "Smile", "Neutral face, move a bit closer",
]
PER_POSE = 5


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python collect.py <student_name>")
    name = sys.argv[1].strip().replace(" ", "_")
    out = config.DATASET_DIR / name 
    out.mkdir(parents=True, exist_ok=True)
    idx = len(list(out.glob("*.jpg")))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Cannot open camera")
    pose, shots, capturing, last = 0, 0, False, 0.0

    while pose < len(POSES):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        locs = face_recognition.face_locations(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        one = len(locs) == 1
        view = frame.copy()
        for (t, r, b, l) in locs:
            cv2.rectangle(view, (l * 2, t * 2), (r * 2, b * 2), (0, 200, 0) if one else (0, 0, 255), 2)

        if capturing and one and time.time() - last > 0.6:
            cv2.imwrite(str(out / f"{idx}.jpg"), frame)
            idx, shots, last = idx + 1, shots + 1, time.time()
            if shots >= PER_POSE:
                capturing, shots, pose = False, 0, pose + 1
                continue

        msg = "capturing..." if capturing else "press SPACE to start"
        cv2.putText(view, f"[{pose + 1}/{len(POSES)}] {POSES[pose]}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(view, f"{msg} | {shots}/{PER_POSE} | total {idx}", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if not one:
            cv2.putText(view, "need exactly ONE face", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("collect", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            capturing = True
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {idx} photos for {name} in {out}")


if __name__ == "__main__":
    main()
