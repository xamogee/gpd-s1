# 002 — Downloading and Experimenting with DINO and Segment Anything

> **Reconstruction note:** The logged activity is historical; the specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 19, 2026

**Duration:** 1 hour · Week 1 · Local environment setup and model experimentation

## Objective

Following the introduction to vision transformers during my mentorship meeting, I began downloading and experimenting with pretrained DINO and SAM models available through Hugging Face.

The objective was not to train a model yet. Instead, I wanted to establish a functional machine learning environment, understand the input and output formats of the models, and determine how their capabilities could eventually be incorporated into a game piece detection pipeline.

## Step 1 — Establishing the development environment

A separate Python environment prevents machine learning dependencies from interfering with other robotics software and makes the project easier to reproduce.

For this reconstruction, Python 3.11 and PyTorch are used as the initial desktop development environment.

```bash
mkdir frc-game-piece-detection
cd frc-game-piece-detection

python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the necessary packages:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install transformers==4.55.4
python -m pip install pillow opencv-python numpy
```

The PyTorch build must be compatible with the host computer's CPU or GPU. CUDA-enabled systems may require a different installation command from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

Record the installed dependencies:

```bash
pip freeze > requirements.txt
```

The initial project structure should be organized as follows:

```
frc-game-piece-detection/
├── .venv/
├── data/
│   ├── images/
│   ├── videos/
│   └── reference/
├── outputs/
├── models.py
└── requirements.txt
```

Create these directories manually or through the terminal.

## Step 2 — Selecting pretrained models

Hugging Face provides downloadable pretrained model checkpoints along with their corresponding image preprocessing configurations.

| Model | Hugging Face checkpoint |
| --- | --- |
| DINOv2 Small | `facebook/dinov2-small` |
| Segment Anything ViT Base | `facebook/sam-vit-base` |

DINOv2 Small is a reasonable starting point because its smaller architecture reduces computational requirements relative to larger DINOv2 variants. SAM ViT Base serves a similar role within the original SAM model family.

These are reconstruction choices. The original activity log does not specify the exact model variants downloaded.

Model repositories: [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) · [SAM ViT Base](https://huggingface.co/facebook/sam-vit-base).

## Step 3 — Loading the models

Create a file named `models.py`. This file will serve as the shared foundation for subsequent experiments.

```python
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    SamProcessor,
    SamModel
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINO_ID = "facebook/dinov2-small"
SAM_ID = "facebook/sam-vit-base"

dino_processor = AutoImageProcessor.from_pretrained(DINO_ID)
dino_model = AutoModel.from_pretrained(DINO_ID)
dino_model = dino_model.to(DEVICE).eval()

sam_processor = SamProcessor.from_pretrained(SAM_ID)
sam_model = SamModel.from_pretrained(SAM_ID)
sam_model = sam_model.to(DEVICE).eval()

@torch.inference_mode()
def extract_features(image):
    image = image.convert("RGB").resize((224, 224))

    inputs = dino_processor(
        images=image,
        return_tensors="pt",
        do_resize=False,
        do_center_crop=False
    ).to(DEVICE)

    outputs = dino_model(**inputs)

    return outputs.last_hidden_state

@torch.inference_mode()
def segment(image, point):
    inputs = sam_processor(
        images=image.convert("RGB"),
        input_points=[[[float(point[0]), float(point[1])]]],
        input_labels=[[[1]]],
        return_tensors="pt"
    ).to(DEVICE)

    outputs = sam_model(**inputs)

    masks = sam_processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu()
    )

    best = outputs.iou_scores[0, 0].argmax().item()
    mask = masks[0][0, best].numpy()

    return mask
```

The program automatically selects a CUDA-compatible GPU when available. Both models are placed into evaluation mode, and gradient calculations are disabled because the experiment concerns inference rather than training.

SAM receives a point prompt in the coordinate system of the original image. The model produces candidate segmentation masks, from which the implementation selects the mask with the highest estimated quality score.

## Step 4 — Testing DINO feature extraction

Place an image containing a recognizable object inside `data/images/` and name it `sample.jpg`.

Create `test_dino.py`:

```python
from PIL import Image
from models import extract_features, DEVICE

image = Image.open("data/images/sample.jpg")

features = extract_features(image)

print("Device:", DEVICE)
print("Feature shape:", features.shape)
print("Image embedding shape:", features[:, 0, :].shape)
print("Patch features shape:", features[:, 1:, :].shape)
```

Run the program:

```bash
python test_dino.py
```

For the selected DINOv2 Small checkpoint and 224 × 224 input, the expected feature tensor dimensions are:

```
Feature shape:       [1, 257, 384]
Image embedding:     [1, 384]
Patch features:      [1, 256, 384]
```

The 257 tokens consist of 256 image patch tokens and one classification token. The 384-dimensional vectors encode the model's learned representation of the image. These dimensions follow from the selected model architecture, rather than being measured experimental results.

## Step 5 — Testing SAM segmentation

The next experiment involves providing SAM with a point inside an object and evaluating whether it can isolate the corresponding object from its surroundings.

Create `test_sam.py`:

```python
import numpy as np
from PIL import Image
from models import segment

image = Image.open("data/images/sample.jpg").convert("RGB")

print("Image dimensions:", image.size)

x = int(input("Object center x: "))
y = int(input("Object center y: "))

mask = segment(image, (x, y))

original = np.array(image)
overlay = original.copy()

overlay[mask] = [0, 255, 0]

result = (
    0.65 * original + 0.35 * overlay
).astype(np.uint8)

Image.fromarray(result).save("outputs/sam_overlay.jpg")

Image.fromarray(
    mask.astype(np.uint8) * 255
).save("outputs/sam_mask.png")
```

Run:

```bash
python test_sam.py
```

Inspect the original image using an image viewer, determine a pixel coordinate inside the target object, and enter it when prompted.

The program saves both a binary segmentation mask and a visual overlay.

## Experimental verification

| Test | Expected behavior |
| --- | --- |
| Model initialization | Both checkpoints load without errors |
| Feature extraction | DINO returns a valid feature tensor |
| Coordinate prompt | SAM accepts the selected point |
| Mask generation | Mask dimensions match the original image |
| Visualization | Selected object region is highlighted |
| Repeated execution | Cached weights can be reused |

Model downloads and initialization should be performed before benchmarking. Otherwise, the initial loading time could be incorrectly interpreted as inference latency.

## Engineering significance and reflection

The important outcome of this stage was the establishment of an initial path toward using pretrained machine learning models for FRC perception.

DINO and SAM perform complementary functions. DINO provides a representation that could help recognize an object, while SAM can isolate an object once an approximate location is supplied.

However, a manually provided point is not sufficient for autonomous game piece detection. The eventual system must determine an object's location without requiring human interaction. A later experiment would investigate how DINO feature similarities could be used to automatically generate a point prompt for SAM.

**Notebook evidence to attach:** terminal output showing successful model initialization, the original test image, a generated segmentation mask, and the overlay visualization.

**Original activity reference:** 260914 Mentorship Log.pdf, page 1, Saturday: downloading and experimenting with DINO and SAM models from Hugging Face. Date inferred from the weekday.