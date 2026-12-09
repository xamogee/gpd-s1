from ultralytics import YOLO
import json
from pathlib import Path


def main():
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    out = Path("outputs/validation_predictions")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in model.predict(
        source="dataset/valid/images",
        imgsz=640,
        conf=0.25,
        iou=0.5,
        stream=True,
        verbose=False,
    ):
        stem = Path(r.path).stem
        r.save(filename=str(out / f"{stem}.jpg"))
        rows.append(
            {
                "image": str(r.path),
                "boxes": r.boxes.xyxy.cpu().tolist(),
                "scores": r.boxes.conf.cpu().tolist(),
                "classes": r.boxes.cls.cpu().int().tolist(),
            }
        )
    (out / "predictions.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
