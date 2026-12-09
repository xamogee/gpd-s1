# 016 — Out-of-Context Testing and Game Piece Generalization

**Date:** Not supplied · **Duration:** Not supplied · Robustness and domain-shift evaluation

> **Source and reconstruction note:** The project author identified a separate out-of-context testing activity. The date, environments, checkpoint, number of images and experimental results are not supplied. This notebook describes a reproducible challenge-set experiment; its proposed examples and decision thresholds are not historical findings.
> 

## Objective

A detector trained on photographs taken primarily within an FRC field may learn useful object features, but it may also learn environmental correlations. For instance, if the target game piece appears almost exclusively on a particular carpet, the model may treat that carpet or nearby field structure as part of its recognition signal.

Out-of-context testing investigates whether the model can recognize the game piece independently of its typical competition environment. The goal is to distinguish recognition of the physical object from recognition of the scene in which it usually appears.

This is a separate experiment from field photography. Field data tests representative deployment conditions; out-of-context data deliberately changes those conditions to probe generalization.

## 1 — Formulate a testable hypothesis

Hypothesis: if the trained detector has learned meaningful object-specific features, it should continue detecting the same game piece when its surrounding background changes, provided the piece remains visible at a comparable scale and image quality.

Alternative explanation: a substantial performance drop after changing the background could indicate context dependence. Other factors, such as exposure, camera angle or object scale, may also account for the drop. The experiment must control those variables before attributing failures specifically to background.

The out-of-context test is not intended to prove that the model must work in every conceivable environment. It is a diagnostic for understanding how recognition transfers to unfamiliar scenes.

## 2 — Freeze the model and inference settings

Select the trained checkpoint from the preceding detector experiments. Record its checksum and exact class mapping. Freeze preprocessing, input resolution, confidence threshold and non-maximum suppression threshold before evaluating either test group.

```yaml
experiment_id: gpd-context-challenge-001
checkpoint: runs/gpd/baseline_001/weights/best.pt
checkpoint_sha256: TO_BE_RECORDED
model_family: illustrative_yolov8n
image_size: 640
confidence_threshold: 0.25  # replace with validated operating point
nms_iou: 0.50
matching_iou: 0.50
test_groups:
  - field_positive
  - nonfield_positive
  - field_negative
  - nonfield_negative
```

The confidence and NMS values are proposed defaults, not actual settings. Use the project's validated values where available. Do not choose a new threshold after observing the final challenge set and then describe that same challenge set as an untouched final test.

## 3 — Construct a controlled test matrix

Use the same physical game piece in multiple environments. Where practical, pair photographs with equivalent object distance, camera orientation, target scale and illumination.

| Group | Purpose | Example proposed scene |
| --- | --- | --- |
| Field positive | Reference recognition | Game piece on field carpet |
| Nonfield positive | Test background transfer | Same piece on a classroom floor, table or workshop floor |
| Field negative | Measure field-context false positives | Empty field containing normal structures |
| Nonfield negative | Measure unfamiliar-background false positives | Similar-colored or similarly shaped non-target objects |
| Paired positives | Isolate background effect | Same piece, camera pose and comparable scale in two settings |

Other useful challenge conditions include atypical backgrounds, clutter, varied lighting and partially occluded pieces. Treat each as a separately labeled condition rather than combining all changes and attributing the result to one variable.

Keep collection sessions independent from training. Do not use internet images without verifying their object identity and usage permissions. Where possible, use actual original photographs so the conditions and object identity are known.

## 4 — Prepare the challenge set and ground truth

Create a dedicated directory, separate from the training dataset:

```
data/context_test/
  manifest.csv
  images/
    field_001.jpg
    nonfield_001.jpg
    field_empty_001.jpg
    nonfield_empty_001.jpg
    ...
  labels/
    field_001.txt
    nonfield_001.txt
    field_empty_001.txt
    nonfield_empty_001.txt
    ...
```

Use the same YOLO normalized annotation convention and class mapping as the training dataset. Every confirmed negative must have an explicitly empty label file. A missing label is an error, not an automatic negative.

Example manifest schema, with filenames and group values shown only as illustrations:

```
filename,group,pair_id
field_001.jpg,field_positive,pair_001
nonfield_001.jpg,nonfield_positive,pair_001
field_empty_001.jpg,field_negative,
nonfield_empty_001.jpg,nonfield_negative,
```

Use a unique pair ID for each controlled comparison. Independent scenes should not receive a shared ID merely because the same game piece appears in both images.

## 5 — Define object-level matching

For each prediction, compare its bounding box to ground-truth boxes of the same class. Count a prediction as a true positive only if its IoU meets the fixed threshold and the ground-truth object has not already been matched to a higher-scoring prediction.

$$
IoU=\frac{|B_p\cap B_g|}{|B_p\cup B_g|}
$$

A predicted box that does not match an object is a false positive. A ground-truth object without a matching prediction is a false negative. Multiple predictions for the same object count as one true positive and additional false positives.

Calculate precision and recall separately for each context. Negative groups have no actual objects, so recall is undefined; report false-positive detections per image and the fraction of images with at least one false detection.

## 6 — Implement the challenge-set evaluation

The following script uses the illustrative single-class YOLO checkpoint developed in the earlier reconstruction. Replace the checkpoint and prediction adapter if the historical detector uses a different architecture. It evaluates one fixed operating point; it does not calculate mAP.

```python
# evaluate_context.py
from pathlib import Path
from collections import defaultdict
import csv
import json
import cv2
from ultralytics import YOLO

ROOT = Path("data/context_test")
OUT = Path("outputs/context_test")
OUT.mkdir(parents=True, exist_ok=True)
CONF, NMS, MATCH_IOU = 0.25, 0.5, 0.5
model = YOLO("runs/gpd/baseline_001/weights/best.pt")

def iou(a,b):
    x1,y1 = max(a[0],b[0]),max(a[1],b[1])
    x2,y2 = min(a[2],b[2]),min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    aa = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    bb = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb-inter>0 else 0.0

def load_ground_truth(path,w,h):
    if not path.exists():
        raise FileNotFoundError(path)
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        c,x,y,bw,bh = map(float,line.split())
        if c != 0 or bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid label: {path}: {line}")
        box = [(x-bw/2)*w,(y-bh/2)*h,
               (x+bw/2)*w,(y+bh/2)*h]
        if min(box[0],box[1]) < -0.01 or box[2]>w+.01 or box[3]>h+.01:
            raise ValueError(f"Box outside image: {path}")
        boxes.append(box)
    return boxes

def match(preds,gt):
    used = set()
    tp = fp = 0
    matches = []
    for pred in sorted(preds,key=lambda p:p["score"],reverse=True):
        candidates = [(iou(pred["box"],g),i)
                      for i,g in enumerate(gt) if i not in used]
        best,j = max(candidates,default=(0.0,-1))
        correct = best >= MATCH_IOU and j >= 0 and pred["class_id"] == 0
        if correct:
            tp += 1
            used.add(j)
        else:
            fp += 1
        matches.append({**pred,"matched":correct,"iou":best})
    return tp,fp,len(gt)-len(used),matches

with (ROOT/"manifest.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

totals = defaultdict(lambda:dict(images=0,tp=0,fp=0,fn=0,
                                 negative_images=0,negative_fp_images=0))
details = []
seen = set()

for row in rows:
    filename = row["filename"]
    if filename in seen:
        raise ValueError(f"Duplicate manifest row: {filename}")
    seen.add(filename)
    path = ROOT/"images"/filename
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Unreadable image: {path}")
    h,w = image.shape[:2]
    gt = load_ground_truth(ROOT/"labels"/(path.stem+".txt"),w,h)
    expected_negative = row["group"].endswith("_negative")
    if expected_negative != (len(gt)==0):
        raise ValueError(f"Group/annotation mismatch: {filename}")
    r = model.predict(image,imgsz=640,conf=CONF,iou=NMS,
                      verbose=False)[0]
    preds = [{"box":box,"score":score,"class_id":int(c)}
             for box,score,c in zip(
                 r.boxes.xyxy.cpu().tolist(),
                 r.boxes.conf.cpu().tolist(),
                 r.boxes.cls.cpu().tolist())]
    tp,fp,fn,matches = match(preds,gt)
    group = totals[row["group"]]
    group["images"] += 1
    group["tp"] += tp
    group["fp"] += fp
    group["fn"] += fn
    if not gt:
        group["negative_images"] += 1
        group["negative_fp_images"] += int(fp>0)
    details.append({**row,"ground_truth_count":len(gt),
                    "tp":tp,"fp":fp,"fn":fn,"predictions":matches})
    # Preserve predictions with an obvious visual distinction from GT.
    visual = r.plot()
    for b in gt:
        x1,y1,x2,y2 = map(int,b)
        cv2.rectangle(visual,(x1,y1),(x2,y2),(255,0,0),2)
    cv2.imwrite(str(OUT/(path.stem+"_review.jpg")),visual)

def ratio(a,b):
    return a/b if b else None

summary = []
for name,t in sorted(totals.items()):
    summary.append({"group":name,**t,
        "precision":ratio(t["tp"],t["tp"]+t["fp"]),
        "recall":ratio(t["tp"],t["tp"]+t["fn"]),
        "fp_per_image":ratio(t["fp"],t["images"]),
        "negative_fp_rate":ratio(t["negative_fp_images"],
                                 t["negative_images"])})

(OUT/"details.json").write_text(json.dumps(details,indent=2))
(OUT/"summary.json").write_text(json.dumps(summary,indent=2))
for result in summary:
    print(result)
```

Execute in the desktop training environment:

```bash
python evaluate_context.py
```

The script produces per-image matches, group summaries, and review images with predicted boxes and blue ground-truth boxes. Confirm visually that the rendering and annotation convention agree. Undefined metrics are represented by null rather than falsely reported as zero.

## 7 — Measure the context-related performance difference

For field and nonfield positive groups, define the absolute recall drop as:

$$
\Delta R=R_{\text{field}}-R_{\text{nonfield}}
$$

A positive value means recall is lower outside the field. The difference alone does not establish causation; inspect whether object scale, visibility or other scene variables changed as well.

| Group | Images | TP | FP | FN | Precision | Recall | FP/image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Field positive | — | — | — | — | — | — | — |
| Nonfield positive | — | — | — | — | — | — | — |
| Field negative | — | — | — | — | — | N/A | — |
| Nonfield negative | — | — | — | — | — | N/A | — |

For a simple paired analysis, restrict the comparison to pairs containing one object in each image and report the four outcomes: detected in both, field only, nonfield only, and neither. Record pair counts and avoid overstating small samples.

Hypothetical example: field recall of 0.90 and nonfield recall of 0.70 would produce a drop of 0.20, or 20 percentage points. These values are mathematical examples and not observed project outcomes.

## 8 — Diagnose failures and plan a follow-up

Inspect the raw images and matching details. Organize failure examples into a consistent taxonomy:

| Failure | Possible explanation | Follow-up |
| --- | --- | --- |
| Piece missed only outside field | Context reliance or domain shift | Add diverse backgrounds to training and retest on new held-out scenes |
| Piece missed in both contexts | General recognition/scale problem | Investigate size, labels and visibility |
| Similar object incorrectly detected | Overreliance on color or shape | Add confirmed hard negatives |
| Correct class but poor box | Localization or annotation inconsistency | Review bounding-box conventions and input scale |
| Confidence fluctuates across similar scenes | Sensitivity to exposure or context | Collect matched lighting/background pairs |
| Empty field produces detection | Field background correlation | Add empty-field negatives |

If training changes are required, create a new dataset version containing newly collected training examples, not the challenge set itself. Reserve a fresh independent test set for the revised model. Keep the original challenge results to demonstrate the historical comparison.

The deployment model does not necessarily need high performance in settings it will never encounter, but pronounced context dependence can signal vulnerability to unfamiliar field layouts, lighting and visual distractions.

## Reflection

Out-of-context testing is a deliberately different form of validation from testing on the competition field. It tests what the model may have learned and where its assumptions break down. A model that transfers across backgrounds has stronger evidence of object-specific recognition, but the strength of that evidence depends on controls, independent data and actual results.

The experiment should ultimately produce a clear, evidence-backed decision about whether the dataset requires more contextual diversity or hard negative examples before the detector is considered ready for robotic use.

**Evidence to attach:** actual testing date and duration, selected checkpoint and hash, paired field/nonfield images, negative examples, manifest and ground truth, summary metrics, false-positive/false-negative review images, and actual conclusions.

**Source:** Project author's instruction identifying an out-of-context testing entry. Exact chronology relative to dated logs is unknown; the page is numbered after the field-photography record for organization.