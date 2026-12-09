# 005 — Implementing a Basic DINO and SAM Object Perception Demonstration

> **Reconstruction note:** The logged activity is historical; specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 25, 2026

**Duration:** 2 hours · Week 2 · Integrated proof of concept

## Objective

I continued investigating vision transformers and began implementing a basic computer vision demonstration using Meta's DINO and SAM models.

The previous experimentation focused primarily on understanding each model independently. The next step was to investigate whether their capabilities could be combined into a single pipeline.

One possible approach was to use DINO to establish an approximate object location and subsequently use SAM to generate a more precise segmentation mask around that location.

The objective of this prototype was to evaluate the concept of automatic object localization and segmentation without requiring a fully trained, game-specific object detector.

## System architecture

```mermaid
flowchart TD
    A[Reference game piece image] --> C[DINO feature extraction]
    B[Target camera image] --> D[DINO patch feature extraction]
    C --> E[Feature similarity comparison]
    D --> E
    E --> F[Similarity heatmap]
    F --> G[Highest-scoring region]
    G --> H[SAM point prompt]
    B --> H
    H --> I[Segmentation mask]
    I --> J[Bounding box and center coordinates]
    J --> K[Annotated output image]
```

The pipeline uses reference-based visual matching. Instead of immediately training a classifier to distinguish game pieces from other objects, it compares the visual features of a reference game piece against different regions of a target image.

This is a reconstructed approach consistent with the logged DINO and SAM experimentation. The exact original demo implementation is not available.

## Step 1 — Preparing a reference image

The first requirement is a reference image containing a clearly identifiable game piece.

The reference image should be tightly cropped around the object so that the extracted features primarily represent the game piece rather than surrounding field elements.

For this experiment, organize two images as follows:

```
data/
├── reference/
│   └── game_piece.jpg
└── images/
    └── field.jpg
```

The reference image contains the isolated example object. The field image contains the scene in which the algorithm will attempt to locate a visually similar object.

At this stage, a frame extracted from existing match footage is sufficient. Dedicated photography of physical game pieces and field conditions will occur during a later data collection stage.

## Step 2 — Extracting patch-level features

The DINO model established in Entry 002 returns a tensor containing the global classification token and individual patch tokens.

For spatial localization, the patch tokens are especially useful because they correspond to different regions of the image.

The classification token can be removed using:

```python
patch_features = features[0, 1:, :]
```

For the reconstructed 224 × 224 input, the resulting tensor contains 256 patch embeddings.

These can be reorganized into a 16 × 16 spatial grid:

```python
feature_grid = patch_features.reshape(
    16, 16, -1
)
```

This creates a spatial representation of the image, with each grid location containing a learned feature vector.

## Step 3 — Measuring visual similarity

Cosine similarity is used to compare the feature vector of the reference object with feature vectors corresponding to regions of the target image.

For two vectors $a$ and $b$:

$$
S(a,b)=\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}
$$

A larger cosine similarity indicates greater alignment between the two feature vectors.

For this prototype, the average reference image patch embedding serves as the representation of the game piece. Each target image patch is then compared against this reference representation.

The resulting scores can be arranged into a two-dimensional similarity heatmap.

## Step 4 — Implementing the integrated prototype

Create a file named `demo.py` using the model functions established during the previous week.

```python
import cv2
import numpy as np
import torch.nn.functional as F

from PIL import Image
from models import extract_features, segment

REFERENCE_PATH = "data/reference/game_piece.jpg"
TARGET_PATH = "data/images/field.jpg"

GRID_SIZE = 16

reference = Image.open(REFERENCE_PATH).convert("RGB")
target = Image.open(TARGET_PATH).convert("RGB")

# Extract reference game piece features.
reference_features = extract_features(reference)
reference_patches = reference_features[0, 1:, :]

reference_vector = reference_patches.mean(dim=0)

reference_vector = F.normalize(
    reference_vector,
    dim=0
)

# Extract target image features.
target_features = extract_features(target)
target_patches = target_features[0, 1:, :]

target_patches = F.normalize(
    target_patches,
    dim=-1
)

# Calculate cosine similarity for every patch.
similarities = target_patches @ reference_vector

heatmap = similarities.reshape(
    GRID_SIZE,
    GRID_SIZE
).cpu().numpy()

# Identify the highest-scoring image patch.
row, col = np.unravel_index(
    np.argmax(heatmap),
    heatmap.shape
)

width, height = target.size

# Convert patch coordinates to original image coordinates.
x = int((col + 0.5) * width / GRID_SIZE)
y = int((row + 0.5) * height / GRID_SIZE)

score = float(heatmap[row, col])

print("Candidate center:", (x, y))
print("Cosine similarity:", score)

# Use the candidate location as a SAM prompt.
mask = segment(target, (x, y))

# Generate an annotated image.
image = np.array(target)

overlay = image.copy()
overlay[mask] = [0, 255, 0]

annotated = (
    0.65 * image + 0.35 * overlay
).astype(np.uint8)

# Convert the mask to a bounding box.
ys, xs = np.where(mask)

if len(xs) > 0:

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max())
    y2 = int(ys.max())

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    print("Candidate bounding box:", [x1, y1, x2, y2])

cv2.circle(
    annotated,
    (x, y),
    6,
    (255, 0, 0),
    -1
)

Image.fromarray(annotated).save(
    "outputs/demo_detection.jpg"
)

Image.fromarray(
    mask.astype(np.uint8) * 255
).save("outputs/demo_mask.png")

# Save a visualization of the similarity scores.
normalized = cv2.normalize(
    heatmap,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

resized = cv2.resize(
    normalized,
    (width, height),
    interpolation=cv2.INTER_LINEAR
)

colored = cv2.applyColorMap(
    resized,
    cv2.COLORMAP_JET
)

cv2.imwrite(
    "outputs/similarity_heatmap.jpg",
    colored
)
```

Run the demonstration:

```bash
python demo.py
```

The expected output artifacts are:

```
outputs/
├── demo_detection.jpg
├── demo_mask.png
└── similarity_heatmap.jpg
```

These provide three different methods of evaluating the prototype. The heatmap indicates where DINO identifies visual similarity, the segmentation mask shows the region selected by SAM, and the detection image illustrates the final candidate localization.

## Step 5 — Understanding spatial resolution limitations

The DINO feature grid contains significantly fewer spatial locations than the original image.

For example, when using a hypothetical 1280 × 720 camera image with a 16 × 16 feature grid, each patch location corresponds approximately to:

$$
\frac{1280}{16}=80\text{ pixels horizontally}
$$

$$
\frac{720}{16}=45\text{ pixels vertically}
$$

As a result, a game piece appearing smaller than a single patch may be difficult to localize accurately.

Increasing the input resolution could improve spatial granularity but would also increase computational costs. For example, increasing the input dimensions from 224 × 224 to 448 × 448 produces four times as many image patches.

| Input resolution | Patch grid | Patch tokens |
| --- | --- | --- |
| 224 × 224 | 16 × 16 | 256 |
| 336 × 336 | 24 × 24 | 576 |
| 448 × 448 | 32 × 32 | 1,024 |

Standard global self-attention involves relationships between pairs of tokens, so its computational and memory requirements can increase substantially as image resolution increases.

The demonstration also stretches images to a square before DINO processing. Although the code maps the resulting coordinates back to the original image dimensions, this resizing can distort object appearance. An aspect-ratio-preserving preprocessing method should eventually be investigated.

## Step 6 — Evaluating failure modes

A successful proof of concept must establish what happens when the object is not presented under ideal conditions.

| Test condition | Engineering question |
| --- | --- |
| Single unobstructed game piece | Can the correct object be localized? |
| Multiple game pieces | Which candidate is selected? |
| Small distant game piece | Does feature resolution become insufficient? |
| Partially obstructed game piece | Are the remaining visible features sufficient? |
| Similarly colored field element | Does the model confuse color with identity? |
| Empty field | Does the algorithm generate a false detection? |
| Motion-blurred image | Are the learned features still useful? |

One particularly important limitation is that the current algorithm always selects the highest-scoring patch, even when no game piece is present.

The similarity score is not a calibrated detection confidence or probability. A maximum similarity score simply identifies the region most closely matching the reference under this comparison method.

To improve the prototype, a threshold can be established using separate positive and negative calibration images.

```python
if score < calibrated_threshold:
    print("No valid game piece candidate")
else:
    mask = segment(target, (x, y))
```

The `calibrated_threshold` must be determined experimentally. It should not be selected arbitrarily or optimized using the final test dataset.

## Engineering limitations

| Limitation | Cause | Potential improvement |
| --- | --- | --- |
| Single-object detection | Only the maximum similarity patch is selected | Multiple candidate extraction and duplicate suppression |
| False positives | No trained background rejection | Negative examples and calibrated thresholds |
| High computational cost | Two transformer models | Specialized single-model detector |
| Reference sensitivity | One example representation | Multiple reference images or supervised training |
| Imprecise localization | Coarse patch grid | Increased resolution or learned detection head |
| Incorrect segmentation | SAM may isolate a different object | Improved point or bounding box prompts |

## Reflection and next steps

The combined DINO and SAM approach provides a method for investigating whether pretrained visual representations can be used to automatically identify and segment objects.

However, this type of reference-based approach introduces complexity that may be unnecessary for an application with a known and relatively limited set of target objects.

Unlike general-purpose robotic perception, FRC game piece detection does not necessarily require the ability to recognize arbitrary objects. A specialized supervised model could potentially learn the visual characteristics of game pieces directly and generate bounding boxes in a single inference pass.

This motivated further investigation into dataset management, annotation, model training, and Roboflow.

**Notebook evidence to attach:** reference image, target image, similarity heatmap, generated SAM mask, final annotated image, and examples of unsuccessful detections.

**Original activity reference:** 260921 Activity Log.pdf, page 1, Friday: continuing vision transformer research and implementing a basic demonstration using Meta's DINO and SAM models. Date inferred from weekday.