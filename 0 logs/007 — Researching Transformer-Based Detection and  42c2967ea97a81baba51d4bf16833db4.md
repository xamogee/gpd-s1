# 007 — Researching Transformer-Based Detection and Roboflow Training

> **Reconstruction note:** The activity is supported by the mentorship log; the exact architecture, commands, package versions, dataset, hardware and measured outcomes are not documented. The following is a reproducible reference implementation, not a claim that these exact steps or results occurred. Run the code and attach original evidence where available.
> 

**Date:** October 3, 2026

**Duration:** 3 hours · Week of September 28 · Training workflow research

## Objective and engineering question

I continued researching vision transformers and model training through Roboflow. The earlier DINO/SAM demonstration established a possible reference-based recognition workflow, but it requires two models and does not naturally reject empty scenes or return every piece. This session concerns how a supervised detector could instead learn the distinction between game pieces and backgrounds from labeled examples.

The question is not simply which network achieves the highest mAP. It is which model provides useful accuracy, predictable latency and a manageable deployment path on FRC hardware.

## 1 — Establish a controlled comparison

| Candidate | Input and output | Main trade-off |
| --- | --- | --- |
| DINOv2 + SAM (Entry 005) | Reference and RGB image → one candidate mask | Flexible; costly and no automatic background rejection |
| YOLOv8n (example lightweight baseline) | RGB image → class, box, score per candidate | Direct detection; needs labeled examples |
| DETR-style detector | RGB image → fixed set of object queries and predictions | Global context; deployment/operator compatibility varies |
| RF-DETR | RGB image → object detections | Transformer-based option for further benchmarking |

Choose one compact detector as a baseline, then compare alternatives against the same independently held-out images and the same hardware. YOLOv8n is used in the reconstruction because it provides a straightforward, established export path. It is not a verified historical architecture selection.

## 2 — Prepare the dataset contract

Refer to [006 — Investigating Roboflow for Specialized FRC Game Piece Detection](006%20%E2%80%94%20Investigating%20Roboflow%20for%20Specialized%20FRC%20G%2042c2967ea97a8188b28fe3c692960c5d.md) for annotation policy. For an existing preliminary dataset, verify all images have the same class mapping, boxes lie within the image, and negatives contain no unlabeled target pieces. Group images by match or collection session before splitting. Do not use test images for threshold selection or augmentations.

In Roboflow, create a new version from the existing annotated project. Record the version ID, image counts per split, class counts, image resize policy and augmentations. Keep the raw images and unaugmented labels separately. Export the version in YOLOv8 format or another format supported by the candidate model. For this reconstruction, extract to the desktop project root as follows:

```
frc-game-piece-detection/
  dataset/
    data.yaml
    train/images/...
    train/labels/...
    valid/images/...
    valid/labels/...
    test/images/...
    test/labels/...
  outputs/
  experiments/
```

Use an absolute dataset root in data.yaml to avoid framework-dependent relative path resolution.

```yaml
path: /absolute/path/to/frc-game-piece-detection/dataset
train: train/images
val: valid/images
test: test/images
names:
  0: game_piece
```

## 3 — Audit exported annotations before training

Install PyYAML and run from the project root. This script checks normalization, class IDs, image readability and whether the number of labeled objects differs between splits. It assumes the single-class format established in Entry 006. Missing label files are reported, not silently treated as background: review those images and explicitly create an empty file only for confirmed negatives.

```python
# audit_dataset.py
from pathlib import Path
from collections import Counter
import cv2
import hashlib

root = Path("dataset")
seen = {}
errors = []
for split in ("train", "valid", "test"):
    counts = Counter()
    for p in sorted((root/split/"images").glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        counts["images"] += 1
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen and seen[digest][0] != split:
            errors.append(f"Cross-split exact duplicate: {p}, {seen[digest][1]}")
        seen[digest] = (split, p)
        if cv2.imread(str(p)) is None:
            errors.append(f"Unreadable image: {p}")
        lab = root/split/"labels"/(p.stem+".txt")
        if not lab.exists():
            errors.append(f"Missing label (review as possible negative): {p}")
            continue
        rows = lab.read_text().splitlines()
        if not any(r.strip() for r in rows):
            counts["negatives"] += 1
        for r in rows:
            if not r.strip():
                continue
            try:
                c,x,y,w,h = map(float,r.split())
                assert c == 0 and w > 0 and h > 0
                assert min(x-w/2,y-h/2) >= -1e-5
                assert max(x+w/2,y+h/2) <= 1+1e-5
                counts["objects"] += 1
            except (ValueError, AssertionError):
                errors.append(f"Bad annotation: {lab}: {r}")
    print(split, dict(counts))
for e in errors:
    print(e)
raise SystemExit(bool(errors))
```

```bash
python audit_dataset.py
```

Exact hashes cannot detect adjacent frames or slightly recompressed images. Verify the recording/session manifest manually as well. A zero exit code is a format check, not proof of high annotation quality.

## 4 — Design a training experiment before spending compute

A proposed smoke-test and baseline configuration:

| Parameter | Smoke test | Baseline |
| --- | --- | --- |
| Model | YOLOv8n pretrained | Same initialization |
| Input | 640 px | 640 px |
| Epochs | 1 | 50 |
| Batch size | 4 | 8, reduce if memory limited |
| Random seed | 42 | 42 |
| Workers | 0 for troubleshooting | 2–4 if supported |
| Validation | Separate split | Same frozen split |
| Metric | No crashes, correct boxes | mAP50–95, precision, recall, latency |

An epoch is one complete pass through the training set. For example, a dataset with 700 training images and batch size 8 requires roughly 88 batches per epoch, or approximately 4,400 optimizer batches over 50 epochs before considering trainer-specific behavior. This is a planning estimate only.

Install on a supported desktop environment and record the installed versions. Actual training is documented in later entries.

```bash
python -m pip install ultralytics pyyaml
python -m pip freeze > experiments/desktop_requirements.txt
yolo checks
```

## 5 — Record a run manifest

```yaml
experiment_id: gpd-baseline-001
dataset_version: TO_BE_RECORDED
dataset_sha256_or_manifest: TO_BE_RECORDED
model: yolov8n.pt
image_size: 640
batch_size: 8
epochs: 50
seed: 42
hardware: TO_BE_RECORDED
validation_split: valid
test_split: test
```

The most useful property of this approach is reproducibility: when changing the network, freeze the dataset and image size; when changing the dataset, keep the network and training budget constant.

## Results and next steps

This was a research session, not a verified training run. The output is a proposed dataset contract, audit procedure and baseline configuration. The next step is to investigate separate detection heads and dependency compatibility before launching a full run.

**Evidence to attach:** Roboflow dataset version screenshot, architecture comparison notes, dataset audit output, class mapping and proposed run configuration.

**Original activity reference:** 260928 Activity Log.pdf, page 1, Saturday 10/3: continuing exploration of vision transformers and research of model training on Roboflow.

**Technical references:** [Roboflow documentation](https://docs.roboflow.com/) · [Ultralytics training](https://docs.ultralytics.com/modes/train/).