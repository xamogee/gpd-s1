from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    data = str(Path("dataset/data.yaml").resolve())
    device = 0 if torch.cuda.is_available() else "cpu"
    common = dict(
        data=data,
        imgsz=640,
        device=device,
        workers=0,
        seed=42,
        project=str(Path("runs/gpd").resolve()),
        plots=True,
        deterministic=True,
    )
    smoke = YOLO("yolov8n.pt")
    smoke.train(**common, batch=4, epochs=1, name="smoke_001")
    # Start from the same pretrained checkpoint, not smoke weights.
    baseline = YOLO("yolov8n.pt")
    baseline.train(**common, batch=8, epochs=50, patience=15, name="baseline_001")


if __name__ == "__main__":
    main()
