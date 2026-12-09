from pathlib import Path
import csv
import time

import cv2
import numpy as np
import torch
from PIL import Image

from gpd.vision.models import DEVICE, extract_features, segment

VIDEO_PATH = "data/videos/match.mp4"
WARMUP_FRAMES = 5
TEST_FRAMES = 100


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Unable to open match footage")

    results = []

    for i in range(WARMUP_FRAMES + TEST_FRAMES):
        decode_start = time.perf_counter()
        success, frame = cap.read()

        if not success:
            break

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        decode_ms = (time.perf_counter() - decode_start) * 1000

        # Fixed point used to benchmark segmentation cost,
        # not autonomous game piece recognition.
        point = (image.width // 2, image.height // 2)

        synchronize()
        start = time.perf_counter()

        features = extract_features(image)

        synchronize()
        dino_end = time.perf_counter()

        mask = segment(image, point)

        synchronize()
        sam_end = time.perf_counter()

        dino_ms = (dino_end - start) * 1000
        sam_ms = (sam_end - dino_end) * 1000
        pipeline_ms = dino_ms + sam_ms

        if i >= WARMUP_FRAMES:
            results.append([i, decode_ms, dino_ms, sam_ms, pipeline_ms])

    cap.release()

    if not results:
        raise RuntimeError("No benchmark frames processed")

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/benchmark.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["frame", "decode_ms", "dino_ms", "sam_ms", "pipeline_ms"])

        writer.writerows(results)

    latencies = np.array([row[4] for row in results])
    mean = latencies.mean()

    print("Device:", DEVICE)
    print("Measured frames:", len(results))
    print("Mean latency:", round(mean, 2), "ms")
    print("Median:", round(np.median(latencies), 2), "ms")
    print("95th percentile:", round(np.percentile(latencies, 95), 2), "ms")
    print("Pipeline FPS:", round(1000 / mean, 2))


if __name__ == "__main__":
    main()
