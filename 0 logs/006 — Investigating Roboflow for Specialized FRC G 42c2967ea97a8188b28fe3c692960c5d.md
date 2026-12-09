# 006 — Investigating Roboflow for Specialized FRC Game Piece Detection

> **Reconstruction note:** The logged activity is historical; specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 26, 2026

**Duration:** 3 hours · Week 2 · Dataset infrastructure and model architecture research

## Objective

Following experimentation with pretrained vision transformers and their potential applications to FRC, I began investigating Roboflow as a platform for developing a more specialized computer vision model.

The previous approach involved using pretrained models to extract visual features and generate segmentation masks. Although these models provide considerable flexibility, their general-purpose capabilities may introduce unnecessary computational requirements for a system that only needs to recognize specific FRC game pieces.

Roboflow provides a centralized environment for managing image datasets, annotating objects, generating dataset versions, training models, and preparing models for deployment.

The primary objective of this investigation was to understand the complete workflow required to develop a custom object detection model, rather than relying exclusively on pretrained general-purpose models.

## Comparing machine learning approaches

| Model type | Output | Suitability for FRC |
| --- | --- | --- |
| Image classification | Image-level class | Cannot localize individual pieces |
| Object detection | Bounding boxes, classes, confidence | Strong candidate for real-time detection |
| Semantic segmentation | Pixel-level categories | Provides detailed object regions |
| Instance segmentation | Individual object masks | Useful for precise manipulation |
| Feature extraction | Learned visual embeddings | Useful for experimental recognition pipelines |

Object detection represents a particularly practical starting point because it directly produces the information necessary for identifying and locating individual game pieces.

Instance segmentation may eventually provide additional benefits, such as determining game piece orientation or visible geometry, but bounding boxes are sufficient for many initial autonomous alignment applications.

## Proposed supervised learning pipeline

```mermaid
flowchart TD
    A[Collect game piece images] --> B[Upload dataset]
    B --> C[Annotate game pieces]
    C --> D[Review annotation quality]
    D --> E[Training / validation / test split]
    E --> F[Preprocessing and augmentation]
    F --> G[Train object detection model]
    G --> H[Evaluate model]
    H --> I{Meets requirements?}
    I -->|No| J[Analyze errors and improve dataset]
    J --> B
    I -->|Yes| K[Export trained model]
    K --> L[Deploy on robot coprocessor]
```

Unlike the earlier DINO and SAM prototype, this approach transfers much of the object recognition problem into the training stage. The trained model can then learn to recognize game pieces directly during inference.

## Step 1 — Understanding the Roboflow project structure

A Roboflow object detection project can be reproduced using the following initial configuration.

| Configuration | Proposed value |
| --- | --- |
| Project name | FRC Game Piece Detection |
| Project type | Object Detection |
| Annotation type | Bounding boxes |
| Initial class | `game_piece` |
| Image source | FRC footage and original photographs |
| Deployment goal | Local inference on edge hardware |

To create the project, navigate to [Roboflow](https://roboflow.com/), establish a workspace, and create a new object detection project. Select the appropriate project visibility based on the intended use of the dataset.

Roboflow allows images to be uploaded, annotated, separated into dataset subsets, and exported for model training.

For an initial prototype containing only one type of game piece, a single-class model simplifies the annotation and training process. If multiple distinct game pieces need to be recognized, separate class labels should be established before large-scale annotation begins.

## Step 2 — Developing a data collection strategy

The effectiveness of a supervised object detection model is heavily dependent on the quality and diversity of its training dataset.

A model trained exclusively on images collected under one set of lighting conditions may perform poorly when exposed to different conditions. Similarly, a model trained primarily on close-up images may struggle to identify distant game pieces.

The dataset should eventually represent conditions that the deployed model will encounter.

| Variable | Desired dataset coverage |
| --- | --- |
| Distance | Close, intermediate, and distant objects |
| Camera angle | Horizontal, downward, and oblique perspectives |
| Lighting | Bright, dim, shadowed, and uneven conditions |
| Object orientation | Different physically possible orientations |
| Occlusion | Unobstructed and partially obstructed pieces |
| Background | Field carpet, field elements, robots, and other objects |
| Object quantity | Zero, one, and multiple game pieces |
| Image quality | Sharp images and realistic motion blur |
| Context | Competition field and non-field environments |

Including images without game pieces is particularly important. These negative examples allow the model to learn that certain background objects should not produce detections.

For the initial phase of the project, existing FRC footage can provide a preliminary source of images. Dedicated field photography and out-of-context testing will be treated as separate subsequent experiments.

## Step 3 — Extracting images from existing footage

Video recordings can provide a relatively convenient method of obtaining training images. However, extracting every frame from a recording would result in a dataset containing many nearly identical images.

For example, a 30 FPS recording lasting two minutes contains:

$$
30\times120=3600\text{ frames}
$$

Many consecutive frames will provide little additional training information.

Instead, the extraction interval can be adjusted to obtain a more manageable initial collection.

Create `extract_frames.py`:

```python
import cv2
from pathlib import Path

VIDEO_PATH = "data/videos/match.mp4"
OUTPUT_DIR = Path("data/extracted/match_01")

SECONDS_BETWEEN_FRAMES = 1.0

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Unable to open video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise RuntimeError("Invalid video frame rate")

interval = max(
    1,
    round(fps * SECONDS_BETWEEN_FRAMES)
)

frame_index = 0
saved_count = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    if frame_index % interval == 0:

        filename = (
            OUTPUT_DIR /
            f"match01_{frame_index:06d}.jpg"
        )

        if cv2.imwrite(str(filename), frame):
            saved_count += 1

    frame_index += 1

cap.release()

print("Video FPS:", fps)
print("Frames saved:", saved_count)
```

Execute:

```bash
python extract_frames.py
```

With a one-second extraction interval, a two-minute recording would produce approximately 120 images rather than 3,600.

The resulting images should still be reviewed manually to remove excessive duplicates, unusable footage, and irrelevant frames. Representative difficult images should be retained because they may help evaluate robustness.

## Step 4 — Establishing annotation standards

An object detection model requires examples of both the visual appearance and location of the objects it is expected to recognize.

In Roboflow, each visible game piece can be annotated by drawing a bounding box around it and assigning the correct class.

Inconsistent annotations create conflicting training signals. A consistent annotation policy should therefore be established before annotating a substantial dataset.

| Situation | Proposed annotation policy |
| --- | --- |
| Fully visible game piece | Tight box around the visible object |
| Partially occluded game piece | Annotate the visible extent if recognizable |
| Game piece partially outside the image | Annotate the visible portion |
| Multiple game pieces | Create a separate box for each recognizable piece |
| Empty image | Retain as a negative example |
| Ambiguous or unrecognizable object | Exclude the image for manual review |
| Shadows and reflections | Do not label as game pieces |
| Similarly colored objects | Do not label as game pieces |

Bounding boxes should minimize unnecessary background while still containing the complete visible extent of the object.

For multiple instances, each instance must receive its own annotation. Drawing a single bounding box around several pieces would incorrectly teach the model to treat multiple objects as one.

### Understanding the annotation format

Many object detection models use the YOLO annotation format, which represents bounding boxes with normalized coordinates.

Each object is stored as:

```
class_id x_center y_center width height
```

The four coordinates are normalized relative to the image dimensions.

For example, suppose an illustrative 1280 × 720 image contains a game piece with the following bounding box:

```
x_min = 400
y_min = 300
x_max = 600
y_max = 500
```

The normalized horizontal center is:

$$
x_c=\frac{400+600}{2(1280)}=0.390625
$$

The normalized vertical center is:

$$
y_c=\frac{300+500}{2(720)}=0.555556
$$

The normalized width and height are:

$$
w=\frac{600-400}{1280}=0.156250
$$

$$
h=\frac{500-300}{720}=0.277778
$$

The resulting annotation for class zero would be:

```
0 0.390625 0.555556 0.156250 0.277778
```

This representation allows annotations to remain proportional to their corresponding images.

Roboflow can export annotations in multiple formats, allowing the same labeled dataset to be used with different training frameworks.

## Step 5 — Establishing training, validation, and test datasets

A model's performance must be evaluated on images that were not used to train it.

A reasonable initial dataset division is:

| Dataset subset | Proposed proportion | Purpose |
| --- | --- | --- |
| Training | 70% | Learn model parameters |
| Validation | 20% | Evaluate and tune model development |
| Testing | 10% | Independent final evaluation |

For a hypothetical dataset containing 1,000 images, this would correspond to 700 training images, 200 validation images, and 100 testing images.

These counts are illustrative, not the project's actual dataset size.

One particularly important consideration is **data leakage**.

If consecutive frames from the same video recording are randomly distributed across the training and testing subsets, the model may encounter nearly identical images in both subsets. This could cause test performance to appear considerably better than performance on genuinely unfamiliar footage.

A more rigorous approach would assign complete recordings or collection sessions to individual subsets.

```
Training
├── Match recording A
├── Match recording B
└── Collection session A

Validation
├── Match recording C
└── Collection session B

Testing
├── Match recording D
└── Collection session C
```

The exact proportions are less important than ensuring that the evaluation subsets are meaningfully independent and contain appropriate examples of the target objects.

## Step 6 — Investigating preprocessing and augmentation

Preprocessing standardizes images before they are provided to the model. Augmentation introduces controlled variation into the training dataset.

| Operation | Proposed configuration | Rationale |
| --- | --- | --- |
| Auto-orientation | Enabled | Normalize image orientation |
| Image resizing | 640 × 640 with padding | Standardize model input |
| Horizontal flip | Optional | Simulate reversed viewpoints |
| Rotation | Approximately ±10° | Simulate changes in camera angle |
| Brightness | Approximately ±20% | Simulate lighting variation |
| Blur | Mild | Simulate camera motion or focus variation |
| Exposure | Mild variation | Simulate automatic exposure changes |

These values are starting points to investigate, not historically recorded training parameters.

Augmentations should remain physically plausible. Excessive modifications may create images that do not represent actual FRC conditions.

Furthermore, augmentation should primarily be applied to training images. The validation and test subsets should generally preserve realistic, unmodified conditions, apart from necessary model input preprocessing.

## Step 7 — Researching potential model architectures

Roboflow's dataset management workflow allows the labeled dataset to remain relatively independent of the model architecture eventually selected.

| Architecture | Primary approach | Potential advantage |
| --- | --- | --- |
| DINOv2 + SAM | Feature matching and segmentation | Flexible experimentation |
| YOLO | Single-stage object detection | Efficient real-time inference |
| DETR | Transformer-based object detection | End-to-end detection |
| RF-DETR | Transformer-based object detection | Candidate for balancing accuracy and speed |
| MobileNet-SSD | Lightweight object detection | Lower computational requirements |

A lightweight detector represents a logical candidate for testing on limited onboard hardware. Transformer-based detectors also remain relevant because they potentially combine the advantages of learned contextual representations with a dedicated object detection architecture.

At this stage, the appropriate engineering decision is to avoid prematurely selecting a final architecture. The same dataset should ideally be used to compare multiple candidate models under controlled conditions.

## Step 8 — Preparing for model export and training

Once a preliminary annotated dataset has been assembled, Roboflow's dataset versioning feature can be used to preserve the exact dataset configuration used during an experiment.

A future exported YOLO-format dataset would typically resemble:

```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

An illustrative `data.yaml` file:

```yaml
path: .
train: train/images
val: valid/images
test: test/images

nc: 1

names:
  0: game_piece
```

The actual paths and class names should match the exported dataset.

Versioning is particularly important because changing annotations, augmentations, or dataset subsets can alter model performance. Without recording these changes, it becomes difficult to determine whether a performance improvement resulted from a different architecture or simply from a better dataset.

Roboflow supports dataset version creation and exporting labeled datasets for external model training. See [Roboflow documentation](https://docs.roboflow.com/).

## Step 9 — Defining model evaluation metrics

When the specialized detector is eventually trained, accuracy should be measured using standardized object detection metrics rather than relying exclusively on visual inspection.

**Precision** measures the proportion of predicted detections that are correct.

$$
\text{Precision}=\frac{TP}{TP+FP}
$$

**Recall** measures the proportion of actual objects that are successfully detected.

$$
\text{Recall}=\frac{TP}{TP+FN}
$$

**Intersection over Union (IoU)** measures how closely a predicted bounding box overlaps its corresponding ground-truth annotation.

$$
IoU=\frac{|B_{\text{prediction}}\cap B_{\text{actual}}|}{|B_{\text{prediction}}\cup B_{\text{actual}}|}
$$

**Mean Average Precision (mAP)** summarizes detection precision across recall levels and classes at specified IoU thresholds.

| Metric | Engineering significance |
| --- | --- |
| Precision | Avoid driving toward nonexistent game pieces |
| Recall | Minimize missed collection opportunities |
| IoU | Evaluate localization accuracy |
| mAP@50 | Evaluate detection performance at IoU 0.50 |
| mAP@50–95 | Evaluate performance across stricter localization thresholds |
| Inference latency | Evaluate responsiveness |
| Memory consumption | Evaluate hardware compatibility |
| Sustained FPS | Evaluate continuous operation |

A model with high detection accuracy but unacceptable inference latency may be unsuitable for deployment. Conversely, a fast model with frequent false positives may cause unreliable autonomous behavior.

The final model should be selected based on the combined requirements of accuracy, robustness, and computational efficiency.

## Reflection and next steps

The investigation into Roboflow represented a transition in the project's development direction.

The earlier stages primarily investigated the capabilities of pretrained vision transformers. The next phase would focus on developing a supervised model specifically intended to recognize FRC game pieces.

Rather than requiring separate feature extraction, similarity matching, and segmentation stages for every inference, a specialized model could potentially perform game piece recognition and localization within a single architecture.

Roboflow also introduced a structured process for managing the training data itself. The reliability of the model would depend not only on its architecture but also on the quality of the images, annotations, evaluation procedures, and dataset versions used throughout development.

The next step was to continue investigating available training architectures, develop an initial dataset, and establish a baseline model against which subsequent improvements could be measured.

**Notebook evidence to attach:** Roboflow project screenshot, example annotated image, dataset organization, annotation export sample, and architecture comparison notes.

**Original activity reference:** 260921 Activity Log.pdf, page 1, Saturday: investigating Roboflow for potential implementation into FRC scouting or game piece detection. Date inferred from weekday.

## Future journal continuity

Two additional activities will be documented separately in a subsequent phase: field photography and original dataset collection (different distances, orientations, lighting and occlusion), and out-of-context testing of the trained model (generalization, background dependence and domain shift). These activities are not assigned dates or reported results here.