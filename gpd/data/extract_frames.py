import cv2
from pathlib import Path

VIDEO_PATH = "data/videos/match.mp4"
OUTPUT_DIR = Path("data/extracted/match_01")

SECONDS_BETWEEN_FRAMES = 1.0


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("Invalid video frame rate")

    interval = max(1, round(fps * SECONDS_BETWEEN_FRAMES))

    frame_index = 0
    saved_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index % interval == 0:
            filename = OUTPUT_DIR / f"match01_{frame_index:06d}.jpg"

            if cv2.imwrite(str(filename), frame):
                saved_count += 1

        frame_index += 1

    cap.release()

    print("Video FPS:", fps)
    print("Frames saved:", saved_count)


if __name__ == "__main__":
    main()
