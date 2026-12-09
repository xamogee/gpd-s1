# 013 — Reviewing Vision Transformer Development with the Mentor

> **Reconstruction note:** The recorded activity is historical. The procedures, scripts, model choice and configuration here are reference examples; original code and results are not supplied. No measured outcomes have been invented.
> 

**Date:** November 5, 2026

**Duration:** 2 hours total mentorship session, including non-GPD activities · Week of November 2

## Objective

During this mentorship session I shadowed pull request and project-management work, discussed the iSpaRo conference, and worked on a vision transformer. Only the vision-related portion is included here. The log does not explicitly identify the transformer as the GPD model, so the following is a related technical review, not a verified account of which code was edited.

## 1 — Define a repeatable transformer comparison

The original DINO/SAM prototype is useful as a reference point, even after beginning supervised detector training. It allows the recognition capability of a general-purpose visual representation to be compared with the performance of a task-specific detector.

Select a fixed set of validation images covering game pieces close to the camera, small distant pieces, cluttered backgrounds and empty scenes. Preserve the original images, annotations and split assignments. Do not use images from the final test set to select thresholds or design changes.

| Candidate | Output | Evaluation limitation |
| --- | --- | --- |
| Entry 005 DINO/SAM prototype | Highest-scoring patch and prompted mask | Single candidate; requires a threshold to reject negatives |
| Supervised detector | Multiple class-labeled boxes and scores | Requires labeled data |
| Optional transformer detector | Multiple class-labeled boxes and scores | Deployment compatibility must be tested |

If comparing candidates, use the same original-image coordinate convention and the same matching rule. A segmentation mask can be converted to its enclosing box. Do not compare cosine similarity directly with a trained detector's probability-like score.

## 2 — Investigate feature-map behavior

Use the DINO feature extractor from Entry 002 to measure how sensitive its feature representation is to the appearance of a reference game piece under a controlled image transformation. This is an illustrative experiment, not an observed conference or mentorship result.

```python
# feature_stability.py
from PIL import Image, ImageEnhance
import torch.nn.functional as F
from models import extract_features

image = Image.open("data/reference/game_piece.jpg").convert("RGB")
variants = {
    "original": image,
    "darkened": ImageEnhance.Brightness(image).enhance(0.65),
    "brightened": ImageEnhance.Brightness(image).enhance(1.25),
    "low_contrast": ImageEnhance.Contrast(image).enhance(0.65),
    "flipped": image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
}

def embedding(im):
    patches = extract_features(im)[0,1:,:]
    return F.normalize(patches.mean(dim=0),dim=0)

reference = embedding(image)
for name, im in variants.items():
    score = (reference @ embedding(im)).item()
    print(name, round(score,5))
```

This experiment measures stability of a pooled visual embedding. It does not demonstrate correct localization or object detection. Repeat across many distinct reference images and include non-game-piece images to investigate whether positive and negative scores are separable.

## 3 — Establish a software review checklist

The mentorship exposure to pull requests is directly relevant to reproducibility. A detector modification should document which file changed, why the change was necessary, and how to verify it.

```bash
git status
git diff
python -m pip check
python detection_contract.py
git diff --check
```

Use these commands only inside an initialized project repository with the previous scripts present. Keep large video datasets, model checkpoints and credentials outside ordinary source commits; track their paths, checksums and provenance in manifests.

## 4 — Identify deployment questions

The next step is to establish whether the selected detection model can operate on an onboard coprocessor. A desktop implementation that uses a recent Python version, CUDA build and model framework cannot necessarily be copied unchanged onto a Jetson Nano.

Record the target device model, operating system, JetPack/L4T version, available RAM, power mode and supported inference runtimes. Then select an export format only after checking compatibility. Maintain a desktop reference prediction set to compare against the onboard output.

## Reflection

This session bridges general-purpose transformer research and the practical software engineering necessary to turn an experimental detector into a maintainable component. Actual mentor recommendations, pull requests and transformer code changes should be added if available.

**Evidence to attach:** actual transformer experiment files, feature comparison output, source changes, mentor notes and deployment questions.

**Original activity reference:** Activity Log.pdf-4-1.pdf, page 1, week of November 2, Thursday: shadowing PRs/project management, discussion of iSpaRo and working on vision transformer. Date inferred from weekday. The specific connection to the GPD model is indirect; no unrelated coursework is included.