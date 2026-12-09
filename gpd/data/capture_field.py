from pathlib import Path
from datetime import datetime, timezone
import csv
import cv2
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--session", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--distance-m", type=float, default=None)
    args = p.parse_args()

    root = Path("data/field_raw") / args.session
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.csv"
    new_manifest = not manifest.exists()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot open the requested camera")

    try:
        with manifest.open("a", newline="") as f:
            writer = csv.writer(f)
            if new_manifest:
                writer.writerow(
                    [
                        "filename",
                        "session",
                        "utc_capture_time",
                        "condition",
                        "distance_m",
                        "width",
                        "height",
                    ]
                )
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera frame acquisition failed")
                preview = frame.copy()
                cv2.putText(
                    preview,
                    "SPACE: save | Q: quit",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Field capture", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == 32:
                    now = datetime.now(timezone.utc)
                    name = now.strftime("%Y%m%dT%H%M%S_%fZ") + ".jpg"
                    if not cv2.imwrite(str(root / name), frame):
                        raise RuntimeError("Image write failed")
                    h, w = frame.shape[:2]
                    writer.writerow(
                        [
                            name,
                            args.session,
                            now.isoformat(),
                            args.condition,
                            args.distance_m,
                            w,
                            h,
                        ]
                    )
                    f.flush()
                    print("Saved", name)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
