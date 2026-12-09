# 009 — Researching Depth Anything and JPL Perception, and Training a Multiheaded Detector

> **Reconstruction note:** The activity is supported by the mentorship log; the exact architecture, commands, package versions, dataset, hardware and measured outcomes are not documented. The following is a reproducible reference implementation, not a claim that these exact steps or results occurred. Run the code and attach original evidence where available.
> 

**Date:** October 17, 2026

**Duration:** 4 hours · Week of October 12 · Model training and applied perception research

## Objective

I researched Depth Anything and the visual processing engine at NASA's Jet Propulsion Laboratory and worked on training a multiheaded model on the project dataset. These topics are connected by the idea of producing multiple types of useful perception information from camera images.

The log does not specify the training framework, dataset version, heads, hyperparameters or performance. This reconstruction uses the compact YOLO detection baseline from Entries 007–008, with an independent depth experiment as an optional comparison rather than claiming that depth was integrated into the trained model.

## 1 — Research the difference between object detection and depth

Depth Anything V2 provides monocular depth estimation. Its general relative-depth variants estimate relative scene structure, not calibrated distances in meters. Separate metric variants exist; even those require validation for an unfamiliar FRC camera and environment.

JPL's Visual Perception Engine is an example of reusing shared learned visual features for different rover perception tasks, reducing duplicated feature-extraction work. The FRC equivalent could be a shared backbone for game piece detection and later spatial reasoning. This analogy is not evidence that JPL's architecture was copied.

| Output | Detection | Relative depth |
| --- | --- | --- |
| Representation | Class, box, score | Dense map of depth-related values |
| Main use | Find and identify each piece | Compare spatial structure |
| Ground truth | Labeled bounding boxes | Depth supervision or comparison |
| Robot-ready distance? | No | Not without metric calibration/validation |

## 2 — Run an optional depth visualization

In a separate desktop environment using the Hugging Face Transformers version from Entry 002, run:

```python
# depth_demo.py
from pathlib import Path
import numpy as np
from PIL import Image
from transformers import pipeline

Path("outputs").mkdir(exist_ok=True)
image = Image.open("data/images/field.jpg").convert("RGB")
estimator = pipeline("depth-estimation",
    model="depth-anything/Depth-Anything-V2-Small-hf")
output = estimator(image)
raw = output["predicted_depth"].detach().cpu().numpy().squeeze()
np.save("outputs/relative_depth.npy", raw)
output["depth"].save("outputs/relative_depth.png")
print(raw.shape, float(raw.min()), float(raw.max()))
```

The rendered depth image is for qualitative inspection. Do not compare its normalized brightness numerically between images or assume values are meters. Do not use this output to command autonomous motion until independently calibrated and validated.

A simple follow-up test is to place an object at several measured distances and compare the median depth-related score inside its bounding box across distances, keeping the camera pose fixed. That tests monotonicity only, not metric accuracy.

## 3 — Freeze the project dataset

Use an existing labeled dataset if available; otherwise the full training experiment cannot be reproduced until the annotation and data collection steps from Entry 006 are completed. The original log states training on a project dataset, but its contents are not attached.

Run the audit from Entry 007, make the dataset root absolute in data.yaml, and record class names and split counts. Keep raw and augmented data separate.

```bash
python audit_dataset.py
python -m pip check
```

For debugging, manually inspect at least several images per split and overlay their ground-truth boxes. If labels are shifted, check normalization and whether preprocessing incorrectly transformed images without updating annotations.

## 4 — Launch a smoke test and baseline training

Train on a desktop GPU if available; do not attempt full training on the legacy Nano as a default. The following program creates a one-epoch smoke test followed by a new independently initialized baseline. Set device to CPU if CUDA is unavailable; CPU runs may take much longer.

```python
# train_baseline.py
from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    data = str(Path("dataset/data.yaml").resolve())
    device = 0 if torch.cuda.is_available() else "cpu"
    common = dict(data=data, imgsz=640, batch=8,
                  device=device, workers=0, seed=42,
                  project="runs/gpd", plots=True,
                  deterministic=True)
    smoke = YOLO("yolov8n.pt")
    smoke.train(**common, epochs=1, name="smoke_001")
    # Start from the same pretrained checkpoint, not smoke weights.
    baseline = YOLO("yolov8n.pt")
    baseline.train(**common, epochs=50, patience=15,
                   name="baseline_001")

if __name__ == "__main__":
    main()
```

```bash
python train_baseline.py
```

If a CUDA out-of-memory error occurs, reduce the batch size to 4, then 2, then 1 and record the changed run configuration. If that is still insufficient, consider a lower input resolution as a separate experiment; do not silently compare different resolutions.

## 5 — Understand the optimization process

The shared detection backbone is updated through the weighted combination of classification and box localization objectives. YOLOv8 also uses distribution focal loss for box regression; the actual weighting depends on the installed trainer configuration.

$$
L=\lambda_{cls}L_{cls}+\lambda_{box}L_{box}+\lambda_{dfl}L_{dfl}
$$

The model adjusts parameters by gradient-based optimization. Validation metrics are used to judge generalization, not directly update the network. Save the trainer's args.yaml rather than assuming defaults remain constant between versions.

## 6 — Inspect artifacts and establish evidence

```
runs/gpd/baseline_001/
  args.yaml
  results.csv
  results.png
  weights/
    best.pt
    last.pt
  validation plots (when generated)
```

The exact output directory can receive an automatic numeric suffix if it already exists; use the trainer-reported save directory.

| Evidence | Interpretation |
| --- | --- |
| Training losses | Did optimization proceed? |
| Validation losses and mAP curves | Is model performance improving on held-out data? |
| Predicted vs ground-truth boxes | Are objects correctly localized? |
| [best.pt](http://best.pt) | Candidate for later evaluation/export |
| [last.pt](http://last.pt) | Checkpoint for exact interrupted-run continuation |

Save the actual dataset version, checkpoint hashes, model summary, train/validation plots and logs. Do not fill in a value from a hypothetical run.

## Results and reflection

The original entry confirms model training and perception research, not completion or specific performance. The reference implementation gives a path to reproduce both a visual-depth experiment and a supervised detector training run. Depth should remain optional until it is proven to add useful information relative to its computational cost.

**Notebook evidence to attach:** article/research notes, depth map and original image, dataset version, actual training log, loss curves, checkpoints, representative detections.

**Original activity reference:** 261019 Activity Log.pdf, page 1, week of 10/12, Saturday: researching Depth Anything and JPL visual processing engine and training a multiheaded model on the project dataset. Date inferred from weekday.

**Technical references:** [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [JPL/Meta Visual Perception Engine](https://ai.meta.com/blog/nasa-jpl-dino-robot-explorers) · [Ultralytics training](https://docs.ultralytics.com/modes/train/).