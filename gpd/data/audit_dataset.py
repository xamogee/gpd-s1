"""Audit the single-class YOLO export used in entries 006 and 007."""

from collections import Counter
from pathlib import Path
import hashlib
import math

import cv2


def read_boxes(label):
    """Read class-zero YOLO boxes and return normalized (x1, y1, x2, y2)."""
    boxes = []
    for number, row in enumerate(label.read_text().splitlines(), start=1):
        if not row.strip():
            continue
        try:
            cls, x, y, width, height = map(float, row.split())
            x1, y1 = x - width / 2, y - height / 2
            x2, y2 = x + width / 2, y + height / 2
            if (
                cls != 0
                or not all(map(math.isfinite, (x1, y1, x2, y2)))
                or width <= 0
                or height <= 0
                or min(x1, y1) < -1e-5
                or max(x2, y2) > 1 + 1e-5
            ):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"Invalid YOLO box at {label}:{number}: {row}") from error
        boxes.append((max(0, x1), max(0, y1), min(1, x2), min(1, y2)))
    return boxes


def main():
    root = Path("dataset")
    seen = {}
    errors = []
    for split in ("train", "valid", "test"):
        counts = Counter(images=0, objects=0, negatives=0)
        for image in sorted((root / split / "images").glob("*")):
            if not image.is_file() or image.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
            }:
                continue
            counts["images"] += 1
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            first_split, first_image = seen.setdefault(digest, (split, image))
            if first_split != split:
                errors.append(f"Cross-split exact duplicate: {image}, {first_image}")
            if cv2.imread(str(image)) is None:
                errors.append(f"Unreadable image: {image}")
            label = root / split / "labels" / (image.stem + ".txt")
            try:
                boxes = read_boxes(label)
            except FileNotFoundError:
                errors.append(f"Missing label (review as possible negative): {label}")
            except ValueError as error:
                errors.append(str(error))
            else:
                counts["objects"] += len(boxes)
                counts["negatives"] += int(not boxes)
        if not counts["images"]:
            errors.append(f"No JPG or PNG images in {root / split / 'images'}")
        print(split, dict(counts))
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
