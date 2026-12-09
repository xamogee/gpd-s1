# 012 — Finding and Auditing External Datasets on GitHub and Kaggle

> **Reconstruction note:** The logged activity is historical; specific architecture, commands, settings and procedures are reproducible examples, not verified historical details. Original metrics, model weights and hardware configurations were not supplied. No experimental results have been invented.
> 

**Date:** October 30, 2026

**Duration:** 1.5 hours · Week beginning October 25 on the log · Dataset expansion

## Objective

I searched GitHub and Kaggle for datasets. In the context of the detection project, this is useful because a model trained from one recording or field setup may encounter a limited range of backgrounds, object appearances and camera perspectives. External datasets could supplement existing examples, but simply combining datasets can create annotation inconsistencies and leakage.

The original log does not name the datasets found or confirm that any were downloaded or merged. This entry describes how to conduct the search and review candidates before adding them to training.

## 1 — Define the search specification

Before searching, identify the exact FRC season/game piece and class mapping used in the existing dataset. Search for that object name rather than generic robotics imagery alone.

Suggested search patterns:

- GitHub: FRC [season] [game piece] object detection dataset; FRC [game piece] YOLO annotations; FRC camera images dataset.
- Kaggle: FIRST Robotics [game piece]; FRC object detection; FRC field image dataset.
- Cross-check any linked Roboflow Universe or original repository for dataset version and license.

Search starting points: [GitHub search](https://github.com/search) · [Kaggle datasets](https://www.kaggle.com/datasets).

## 2 — Record provenance and suitability

Do not import a dataset simply because it contains the right keyword. A repository may contain only trained weights, a link to another dataset, classification labels instead of detection boxes, or images collected in an incompatible setting.

| Review field | Dataset A | Dataset B |
| --- | --- | --- |
| URL / repository | — | — |
| Version / commit | — | — |
| License and redistribution permission | — | — |
| Object class | — | — |
| Season and game piece geometry | — | — |
| Annotation format | — | — |
| Camera perspective | — | — |
| Approximate image count | — | — |
| Negative examples | — | — |
| Known overlap with existing data | — | — |
| Accept / reject and rationale | — | — |

The blank table should be populated from actual sources. Check license terms before downloading, redistributing or publishing images. A public repository is not automatically licensed for every purpose.

## 3 — Download a candidate to an isolated staging directory

Keep imported data separate from the existing dataset until reviewed. Use the source's documented download method. If using a Git repository, clone a verified URL and record its commit; if using Kaggle, download the actual dataset through the official interface or authenticated CLI.

```bash
mkdir -p data/external
# Replace URL and directory with a reviewed candidate.
git clone <reviewed-repository-url> data/external/candidate_a
git -C data/external/candidate_a rev-parse HEAD
```

Do not commit credentials or API tokens. Preserve each dataset's license and original annotations.

## 4 — Normalize class mapping

A YOLO export may use arbitrary class IDs, so verify the source names in data.yaml. If the external dataset has classes ball, robot, and field_element, only a class corresponding to the intended physical game piece should be remapped to game_piece. Do not treat a different game piece or similar-looking object as the target.

For a source label with known verified class ID, create a separate remapped label directory. Retain all original files.

```python
# remap_labels.py
from pathlib import Path

SOURCE = Path("data/external/candidate_a/labels")
DEST = Path("data/staging/candidate_a/labels")
TARGET_SOURCE_ID = 2  # illustrative only; verify from source names
DEST.mkdir(parents=True, exist_ok=True)

for p in SOURCE.glob("*.txt"):
    output = []
    for row in p.read_text().splitlines():
        parts = row.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"Not a YOLO detection row: {p}")
        c = int(parts[0])
        if c == TARGET_SOURCE_ID:
            output.append("0 " + " ".join(parts[1:]))
    (DEST/p.name).write_text("\n".join(output) + ("\n" if output else ""))
```

A resulting empty label is valid only when the image truly contains no intended game pieces. Review target coverage and missing annotations before admitting negatives. If the source uses segmentation polygons or COCO JSON, convert with a verified format-specific parser rather than this script.

## 5 — Check for exact and approximate duplicates

Adjacent frames from shared public match footage can appear in multiple repositories. Exact file hashes catch identical files, but recompression or crops require further inspection.

The following script lists exact duplicates across the original and external data without removing anything.

```python
# find_duplicates.py
from pathlib import Path
import hashlib
from collections import defaultdict

groups = defaultdict(list)
for root in (Path("dataset"), Path("data/external")):
    for p in root.rglob("*"):
        if p.suffix.lower() in {".jpg",".jpeg",".png"} and p.is_file():
            groups[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p))
for digest,paths in groups.items():
    if len(paths)>1:
        print(digest[:12], *paths, sep="\n  ")
```

Use recording metadata or perceptual hashes to flag near-duplicates for manual review. Keep any overlapping test images out of training. Assign all images from one recording or source session to the same split.

## 6 — Evaluate the effect of external data

If a candidate passes the review, create a new Roboflow dataset version, keep the independent validation/test sets fixed, and add the new data only to training. Train from the same starting checkpoint and compare with the original dataset using the same training budget and evaluation protocol.

| Run | Training data | Fixed validation mAP50–95 | Negative FP/image | Distant-object recall |
| --- | --- | --- | --- | --- |
| A | Original only | — | — | — |
| B | Original + reviewed external | — | — | — |

An external dataset should be retained only if its contribution is useful for the intended deployment, not merely because it increases image count.

## Reflection and next steps

The dataset search is a reminder that the bottleneck may be data representation rather than model architecture. The next step is to review which conditions are still missing from the training set and supplement them through appropriate external sources or original field photography.

**Evidence to attach:** actual candidate URLs, licenses, search notes, sample images, class maps, duplicate audit and dataset version if merged.

**Original activity reference:** annotated-Activity Log.pdf-3.pdf, page 1, Friday: finding datasets on GitHub and Kaggle. The week heading reads 10/25/2026; Friday is inferred as 10/30. Relationship to GPD is inferred from the surrounding project work.