# 010 — Training and Evaluating the Game Piece Detection Model

> **Reconstruction note:** The logged activity is historical; specific architecture, commands, settings and procedures are reproducible examples, not verified historical details. Original metrics, model weights and hardware configurations were not supplied. No experimental results have been invented.
> 

**Date:** October 22, 2026

**Duration:** 2 hours · Week of October 19 · Model optimization and validation

## Objective

I continued training the image detection model. The previous session established the process of training a detector with separate localization and classification outputs. The next engineering problem is to determine whether the model is learning useful features rather than simply memorizing the images supplied to it. A completed training run is not sufficient evidence of a useful detector: the model must be assessed on independent images, with failures documented and changes tracked.

The following workflow assumes the illustrative YOLOv8n baseline from Entry 009. If the original model uses a different framework, retain the same evaluation methodology and replace the trainer-specific commands.

## 1 — Recover the previous experiment

Start with the dataset version and checkpoint produced by the preceding run. Do not accidentally train the general-purpose model again when the intention is to continue from a game-piece checkpoint.

```bash
ls runs/gpd/baseline_001/weights
python -m pip check
python audit_dataset.py
```

Copy the original args.yaml and results.csv into an experiment archive. Calculate a checkpoint checksum so that the exact weights used for evaluation can be recovered.

```python
from pathlib import Path
import hashlib
p = Path("runs/gpd/baseline_001/weights/best.pt")
print(p, hashlib.sha256(p.read_bytes()).hexdigest())
```

If the previous run was interrupted, resume the exact run using [last.pt](http://last.pt). If it completed, create a new experiment from [best.pt](http://best.pt) instead. Resume and fine-tuning are different operations: resume restores trainer state; fine-tuning starts a new optimization run.

```python
# resume_training.py — only for an interrupted run
from ultralytics import YOLO
if __name__ == "__main__":
    YOLO("runs/gpd/baseline_001/weights/last.pt").train(resume=True)
```

## 2 — Establish a quantitative validation baseline

Create the following script. It evaluates the saved checkpoint without updating parameters. This uses the validation split, not the final independent test split.

```python
# validate_detector.py
from pathlib import Path
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    result = model.val(
        data=str(Path("dataset/data.yaml").resolve()),
        split="val", imgsz=640, batch=4,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0, plots=True,
        project="runs/gpd", name="validation_baseline"
    )
    print("Precision:", result.box.mp)
    print("Recall:", result.box.mr)
    print("mAP50:", result.box.map50)
    print("mAP50-95:", result.box.map)
```

```bash
python validate_detector.py
```

The validation report should contain both recognition and localization measures. mAP50 allows relatively loose localization, while mAP50–95 measures precision across ten intersection-over-union thresholds between 0.50 and 0.95. A large difference between the two may indicate localization problems, although small objects and annotation consistency should also be considered.

## 3 — Inspect actual predictions

Use a fixed set of validation images representing different object sizes, background complexity and occlusion. Save output images and raw coordinates for error analysis. Confidence 0.25 is an illustrative starting value, not an optimized threshold.

```python
# inspect_predictions.py
from ultralytics import YOLO
import json
from pathlib import Path

model = YOLO("runs/gpd/baseline_001/weights/best.pt")
out = Path("outputs/validation_predictions")
out.mkdir(parents=True, exist_ok=True)
rows = []
for r in model.predict(
        source="dataset/valid/images", imgsz=640,
        conf=0.25, iou=0.5, stream=True, verbose=False):
    stem = Path(r.path).stem
    r.save(filename=str(out/f"{stem}.jpg"))
    rows.append({
        "image": str(r.path),
        "boxes": r.boxes.xyxy.cpu().tolist(),
        "scores": r.boxes.conf.cpu().tolist(),
        "classes": r.boxes.cls.cpu().int().tolist()
    })
(out/"predictions.json").write_text(json.dumps(rows, indent=2))
```

For every false prediction, record the frame name, confidence, target size, lighting condition and failure type. Review ground truth before classifying an apparent false positive: a correctly recognized but unlabeled game piece is actually an annotation error.

| Failure | Diagnostic question | Potential controlled change |
| --- | --- | --- |
| Missed distant piece | Is the target too small at network resolution? | Compare 640 vs 960 input |
| Duplicate boxes | Is NMS suppressing overlapping boxes adequately? | Validation threshold sweep |
| False detection on field | Does the training set contain similar negatives? | Add hard negatives |
| Poor box alignment | Are labels inconsistent? | Review annotation policy |
| Missed occluded piece | Is occlusion represented in training? | Add realistic partial views |
| Strong training but weak validation | Is the dataset narrow or leaking? | Group-based split and more diverse examples |

## 4 — Conduct a controlled fine-tuning experiment

If validation identifies a meaningful opportunity, change only one principal variable. An example is continuing training with a lower learning rate, keeping the same dataset and image resolution. A different dataset version must receive a distinct experiment ID.

```python
# finetune.py
from pathlib import Path
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    model.train(
        data=str(Path("dataset/data.yaml").resolve()),
        imgsz=640, epochs=20, batch=8, workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        seed=42, optimizer="AdamW", lr0=0.0003,
        project="runs/gpd", name="finetune_001",
        plots=True
    )
```

The actual optimizer, learning rate and epoch count from the original session are not known. The above values form a proposed comparison; a fine-tuned checkpoint is not automatically superior to the baseline.

## 5 — Compare results and select a candidate

| Metric | Baseline | Fine-tuned |
| --- | --- | --- |
| Dataset version | Record | Record |
| mAP50 | — | — |
| mAP50–95 | — | — |
| Precision | — | — |
| Recall | — | — |
| False positives on negatives | — | — |
| Mean/P95 inference latency | — | — |

A model intended for robot collection should prioritize the consequences of its mistakes. A false positive can cause the robot to move toward an object that is not a game piece; a false negative may miss an opportunity to collect one. Choose confidence and suppression settings on validation data and freeze them before independent testing.

## Reflection and next steps

The training process needs to be treated as an experiment with a versioned input and measurable output, not a sequence of untracked retraining attempts. The next step is to review the model with my mentor, examine failure cases and determine whether architecture, training or data quality is the main bottleneck.

**Evidence to attach:** actual training logs, checkpoint checksum, validation metrics, annotated predictions, run comparison and examples of failures.

**Original activity reference:** 261026 Activity Log.pdf / Activity Log.pdf-2-1.pdf, page 1, week of October 19, Thursday: training image detection model. Date inferred from weekday.

**Technical references:** [Ultralytics training](https://docs.ultralytics.com/modes/train/) · [Validation](https://docs.ultralytics.com/modes/val/).