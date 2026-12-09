from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import cv2
import yaml

from gpd.data.audit_dataset import read_boxes
from gpd.detector.checkpoint_hash import sha256

ROOT = Path("data/context_test")
OUT = Path("outputs/context_test")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0


def match(preds, gt, matching_iou):
    used = set()
    tp = fp = 0
    matches = []
    for pred in sorted(preds, key=lambda p: p["score"], reverse=True):
        candidates = [
            (iou(pred["box"], g), i) for i, g in enumerate(gt) if i not in used
        ]
        best, j = max(candidates, default=(0.0, -1))
        correct = best >= matching_iou and j >= 0 and pred["class_id"] == 0
        if correct:
            tp += 1
            used.add(j)
        else:
            fp += 1
        matches.append({**pred, "matched": correct, "iou": best})
    return tp, fp, len(gt) - len(used), matches


def ratio(a, b):
    return a / b if b else None


def compare_contexts(summary, details):
    recalls = {row["group"]: row["recall"] for row in summary}
    field, nonfield = recalls.get("field_positive"), recalls.get("nonfield_positive")
    pairs = defaultdict(list)
    for row in details:
        if row["pair_id"]:
            pairs[row["pair_id"]].append(row)
    outcomes = {"both": 0, "field_only": 0, "nonfield_only": 0, "neither": 0}
    excluded = []
    for pair_id, rows in pairs.items():
        by_group = {row["group"]: row for row in rows}
        if (
            len(rows) != 2
            or set(by_group) != {"field_positive", "nonfield_positive"}
            or any(row["ground_truth_count"] != 1 for row in rows)
        ):
            excluded.append(pair_id)
            continue
        detected = (
            bool(by_group["field_positive"]["tp"]),
            bool(by_group["nonfield_positive"]["tp"]),
        )
        outcome = {
            (True, True): "both",
            (True, False): "field_only",
            (False, True): "nonfield_only",
            (False, False): "neither",
        }[detected]
        outcomes[outcome] += 1
    return {
        "absolute_recall_drop": field - nonfield
        if field is not None and nonfield is not None
        else None,
        "paired_outcomes": outcomes,
        "excluded_pair_ids": excluded,
    }


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(
        description="Evaluate the four held-out context groups."
    )
    parser.add_argument("--config", type=Path, default=Path("examples/context.example.yaml"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    checkpoint = Path(settings["checkpoint"])
    actual_hash = sha256(checkpoint)
    expected = settings["checkpoint_sha256"]
    if expected != "TO_BE_RECORDED" and expected != actual_hash:
        raise ValueError(f"Checkpoint checksum mismatch for {checkpoint}")
    if not (0 < settings["matching_iou"] <= 1):
        raise ValueError("matching_iou must be in (0, 1]")
    model = YOLO(str(checkpoint))
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "manifest.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"filename", "group", "pair_id"}.issubset(reader.fieldnames or ()):
            raise ValueError("Manifest needs filename, group and pair_id columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty challenge manifest")

    totals = defaultdict(
        lambda: dict(
            images=0, tp=0, fp=0, fn=0, negative_images=0, negative_fp_images=0
        )
    )
    details = []
    seen = set()

    for row in rows:
        filename = row["filename"]
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Expected an image filename: {filename!r}")
        if row["group"] not in settings["test_groups"]:
            raise ValueError(f"Unknown challenge group: {row['group']}")
        if Path(filename).stem in seen:
            raise ValueError(f"Duplicate manifest row: {filename}")
        seen.add(Path(filename).stem)
        path = ROOT / "images" / filename
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Unreadable image: {path}")
        h, w = image.shape[:2]
        gt = [
            [x1 * w, y1 * h, x2 * w, y2 * h]
            for x1, y1, x2, y2 in read_boxes(ROOT / "labels" / (path.stem + ".txt"))
        ]
        expected_negative = row["group"].endswith("_negative")
        if expected_negative != (len(gt) == 0):
            raise ValueError(f"Group/annotation mismatch: {filename}")
        r = model.predict(
            image,
            imgsz=settings["image_size"],
            conf=settings["confidence_threshold"],
            iou=settings["nms_iou"],
            verbose=False,
        )[0]
        preds = [
            {"box": box, "score": score, "class_id": int(c)}
            for box, score, c in zip(
                r.boxes.xyxy.cpu().tolist(),
                r.boxes.conf.cpu().tolist(),
                r.boxes.cls.cpu().tolist(),
            )
        ]
        tp, fp, fn, matches = match(preds, gt, settings["matching_iou"])
        group = totals[row["group"]]
        group["images"] += 1
        group["tp"] += tp
        group["fp"] += fp
        group["fn"] += fn
        if not gt:
            group["negative_images"] += 1
            group["negative_fp_images"] += int(fp > 0)
        details.append(
            {
                **row,
                "ground_truth_count": len(gt),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "predictions": matches,
            }
        )
        # Preserve predictions with an obvious visual distinction from GT.
        visual = r.plot()
        for b in gt:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(visual, (x1, y1), (x2, y2), (255, 0, 0), 2)
        if not cv2.imwrite(str(OUT / (path.stem + "_review.jpg")), visual):
            raise OSError(f"Unable to save review image for {filename}")

    summary = []
    for name, t in sorted(totals.items()):
        summary.append(
            {
                "group": name,
                **t,
                "precision": ratio(t["tp"], t["tp"] + t["fp"]),
                "recall": ratio(t["tp"], t["tp"] + t["fn"]),
                "fp_per_image": ratio(t["fp"], t["images"]),
                "negative_fp_rate": ratio(
                    t["negative_fp_images"], t["negative_images"]
                ),
            }
        )

    (OUT / "details.json").write_text(json.dumps(details, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for result in summary:
        print(result)
    comparison = compare_contexts(summary, details)
    comparison["checkpoint_sha256"] = actual_hash
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
