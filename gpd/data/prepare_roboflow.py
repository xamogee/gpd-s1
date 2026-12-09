"""Prepare a single-class Roboflow OBB export for this project's detector.

Preserves the source export, converts corners to enclosing detection boxes,
and keeps filename variants together in a reproducible 70/20/10 split.
Filename grouping does not establish independence between capture sessions.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil


def convert_label(path):
    output = []
    for number, row in enumerate(path.read_text().splitlines(), 1):
        if not row.strip():
            continue
        values = list(map(float, row.split()))
        if len(values) != 9 or values[0] != 0:
            raise ValueError(f"Expected class-zero OBB label: {path}:{number}")
        if not all(math.isfinite(v) and -1e-6 <= v <= 1 + 1e-6 for v in values[1:]):
            raise ValueError(f"Invalid normalized coordinates: {path}:{number}")
        coords = [min(1.0, max(0.0, v)) for v in values[1:]]
        left, right = min(coords[0::2]), max(coords[0::2])
        top, bottom = min(coords[1::2]), max(coords[1::2])
        if right <= left or bottom <= top:
            raise ValueError(f"Zero-area box: {path}:{number}")
        box = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        output.append("0 " + " ".join(f"{v:.10f}" for v in box))
    return "\n".join(output) + ("\n" if output else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.dest.resolve()
    targets = [dest / name for name in ("train", "valid", "test", "data.yaml", "preparation.json")]
    if any(p.exists() for p in targets):
        parser.error("Destination already has prepared data; choose a fresh destination.")

    groups = defaultdict(list)
    filenames = set()
    for split in ("train", "valid", "test"):
        for image in sorted((source / split / "images").glob("*")):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if image.name in filenames:
                raise ValueError(f"Repeated image filename: {image.name}")
            filenames.add(image.name)
            label = source / split / "labels" / (image.stem + ".txt")
            text = convert_label(label)
            base = re.sub(r"\.(?:jpg|jpeg|png)$", "", image.name, flags=re.I)
            base = re.sub(r"_(?:jpg|jpeg|png)\.rf\..*$", "", base, flags=re.I)
            group = re.sub(r"-copy-\d+", "", base)
            groups[group].append((image, text, split))
    if len(groups) < 3:
        parser.error("Need at least three source groups for three nonempty splits.")
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    train_end = max(1, min(len(keys) - 2, round(len(keys) * 0.7)))
    valid_end = max(train_end + 1, min(len(keys) - 1, round(len(keys) * 0.9)))
    partitions = {"train": keys[:train_end], "valid": keys[train_end:valid_end], "test": keys[valid_end:]}
    manifest = []
    digests = {}
    for split, selected in partitions.items():
        for group in selected:
            for image, text, old_split in groups[group]:
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if digest in digests and digests[digest] != split:
                    raise ValueError("Exact duplicate spans filename groups; review before preparing.")
                digests[digest] = split
                manifest.append({"source": str(image.relative_to(source)), "image": image.name,
                                 "source_group": group, "original_split": old_split,
                                 "split": split, "sha256": digest, "objects": len(text.splitlines())})

    # All annotations and collisions have been checked before writing files.
    for split, selected in partitions.items():
        for folder in ("images", "labels"):
            (dest / split / folder).mkdir(parents=True, exist_ok=False)
        for group in selected:
            for image, text, _ in groups[group]:
                shutil.copy2(image, dest / split / "images" / image.name)
                (dest / split / "labels" / (image.stem + ".txt")).write_text(text)
    (dest / "data.yaml").write_text(
        f"path: {json.dumps(str(dest))}\ntrain: train/images\nval: valid/images\n"
        "test: test/images\nnames:\n  0: game_piece\n"
    )
    summary = {"source": str(source), "seed": args.seed, "source_class": "Fuel",
               "target_class": "game_piece", "source_groups": len(groups),
               "images_by_split": dict(Counter(row["split"] for row in manifest)),
               "objects": sum(row["objects"] for row in manifest),
               "limitations": ["Filename groups are not independent capture sessions.",
                               "Original export contained no negative images.",
                               "OBB corners converted to enclosing axis-aligned boxes."],
               "files": manifest}
    (dest / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
