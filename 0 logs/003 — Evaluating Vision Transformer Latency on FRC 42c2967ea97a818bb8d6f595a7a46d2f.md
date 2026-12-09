# 003 — Evaluating Vision Transformer Latency on FRC Match Footage

> **Reconstruction note:** The logged activity is historical; the specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 20, 2026

**Duration:** 4 hours · Week 1 · Performance benchmarking and feasibility analysis

## Objective

After beginning experimentation with pretrained vision transformers, I investigated their computational performance using recorded FRC camera footage.

A machine learning model can demonstrate strong visual capabilities when given an individual image, but that does not necessarily make it suitable for robotic applications. A competition robot must continually update its understanding of the surrounding environment while moving.

Latency is particularly important because a prediction may no longer accurately represent the physical environment by the time it reaches the robot's control system.

For this reason, the primary purpose of this experiment was to investigate inference latency and determine the potential suitability of vision transformer pipelines for both FRC scouting and onboard game piece detection.

## Step 1 — Preparing the video input

Using previously recorded FRC match footage avoids introducing variables associated with live camera networking and makes it possible to repeatedly evaluate models using the same input.

Save a locally available match recording as:

```
data/videos/match.mp4
```

For a useful benchmark, the selected footage should contain a variety of conditions, including stationary and moving robots, unobstructed and partially obstructed game pieces, changing camera angles, and areas of the field containing no game pieces.

The footage used for scouting may be recorded from a different perspective than an onboard robot camera. These domains should eventually be evaluated separately.

## Step 2 — Defining the performance metrics

The most important initial measurements are inference latency and effective processing frame rate.

$$
\text{Latency}_{ms}=(t_{\text{end}}-t_{\text{start}})\times1000
$$

For a sequential pipeline processing one frame at a time:

$$
\text{FPS}=\frac{1000}{\text{Mean latency}_{ms}}
$$

| Hypothetical latency | Equivalent processing rate |
| --- | --- |
| 16.7 ms | 60 FPS |
| 33.3 ms | 30 FPS |
| 50 ms | 20 FPS |
| 100 ms | 10 FPS |
| 200 ms | 5 FPS |
| 500 ms | 2 FPS |
| 1,000 ms | 1 FPS |

The values above are mathematical conversions, not results from the original experiment.

In addition to average latency, the 95th-percentile latency should be measured. This indicates how slowly the pipeline operates during its less favorable processing cycles.

## Step 3 — Constructing the video benchmark

Create a file called `benchmark.py`.

The program will use OpenCV to decode video frames and the previously established model functions to measure DINO feature extraction and SAM segmentation.

```python
import csv
import time

import cv2
import numpy as np
import torch
from PIL import Image

from models import DEVICE, extract_features, segment

VIDEO_PATH = "data/videos/match.mp4"
WARMUP_FRAMES = 5
TEST_FRAMES = 100

def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Unable to open match footage")

results = []

for i in range(WARMUP_FRAMES + TEST_FRAMES):

    decode_start = time.perf_counter()
    success, frame = cap.read()

    if not success:
        break

    image = Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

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
        results.append([
            i,
            decode_ms,
            dino_ms,
            sam_ms,
            pipeline_ms
        ])

cap.release()

if not results:
    raise RuntimeError("No benchmark frames processed")

with open("outputs/benchmark.csv", "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "frame",
        "decode_ms",
        "dino_ms",
        "sam_ms",
        "pipeline_ms"
    ])

    writer.writerows(results)

latencies = np.array([row[4] for row in results])
mean = latencies.mean()

print("Device:", DEVICE)
print("Measured frames:", len(results))
print("Mean latency:", round(mean, 2), "ms")
print("Median:", round(np.median(latencies), 2), "ms")
print("95th percentile:", round(np.percentile(latencies, 95), 2), "ms")
print("Pipeline FPS:", round(1000 / mean, 2))
```

Execute the benchmark:

```bash
python benchmark.py
```

The resulting CSV file provides frame-by-frame measurements for later analysis.

GPU synchronization is particularly important because CUDA operations may execute asynchronously. Without synchronization, the recorded elapsed time may not include the full duration of the model's computations.

This benchmark measures feature extraction and prompted segmentation, including their preprocessing and postprocessing costs. It does not yet include automatic object localization, camera transmission, visualization, or robot communication.

## Step 4 — Recording the results

A complete engineering notebook should document the hardware and software environment alongside the benchmark measurements.

| Test configuration | Value to record |
| --- | --- |
| Computer model | Actual hardware |
| Processor | Actual CPU |
| Graphics processor | Actual GPU |
| Available RAM | Measured system specification |
| PyTorch version | Installed version |
| Video resolution | Original recording dimensions |
| DINO input resolution | 224 × 224 in this reconstruction |
| Batch size | 1 |
| Warm-up frames | 5 |
| Measured frames | Up to 100 |

| Model configuration | Mean latency | P95 latency | FPS |
| --- | --- | --- | --- |
| DINOv2 on CPU | — | — | — |
| DINOv2 on GPU | — | — | — |
| SAM on CPU | — | — | — |
| SAM on GPU | — | — | — |
| Combined pipeline on CPU | — | — | — |
| Combined pipeline on GPU | — | — | — |

The original activity log confirms that latency testing occurred but does not contain the measurements. These fields are intentionally left blank.

## Step 5 — Interpreting latency in the context of FRC

An important engineering consideration is that model latency translates into physical positioning error.

For example, consider a hypothetical robot traveling at 3 meters per second toward a stationary game piece.

$$
d=v\Delta t
$$

| Vision latency | Robot displacement during processing |
| --- | --- |
| 33.3 ms | 0.10 m |
| 100 ms | 0.30 m |
| 200 ms | 0.60 m |
| 500 ms | 1.50 m |

A vision prediction generated half a second earlier could therefore represent the game piece's location when the robot was approximately 1.5 meters farther away.

This displacement is not necessarily equal to the final positioning error, because odometry and motion compensation could account for some of it. Nevertheless, it illustrates why prediction timestamps and inference latency matter.

## Comparing scouting and onboard detection

| Consideration | Match scouting | Onboard game piece detection |
| --- | --- | --- |
| Processing deadline | Relatively flexible | Time-sensitive |
| Hardware | Desktop or server possible | Limited onboard hardware |
| Delayed predictions | Often acceptable | Potentially problematic |
| Computationally expensive models | More practical | More difficult |
| Primary objective | Extract match statistics | Support immediate robot behavior |

Offline scouting can tolerate processing that takes longer than the original video duration. Onboard detection, however, must provide timely information to the robot.

## Reflection and next steps

The latency investigation introduced an important trade-off between the general capabilities of a large pretrained vision model and its practical deployment requirements.

Even if a DINO and SAM pipeline demonstrates promising visual recognition capabilities, its suitability for a competition robot cannot be determined without evaluating inference speed on the intended deployment hardware.

A specialized object detection model trained exclusively on FRC game pieces could potentially provide the necessary balance between accuracy and computational efficiency. This became an important direction for subsequent investigation.

**Notebook evidence to attach:** original footage source, benchmark CSV, terminal output, hardware information, and a graph of latency across consecutive frames.

**Original activity reference:** 260914 Mentorship Log.pdf, page 1, Sunday: testing the latency of a vision transformer pipeline on FRC match footage and investigating its use in scouting. Date inferred from the weekday.