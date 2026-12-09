from pathlib import Path
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    model.train(
        data=str(Path("dataset/data.yaml").resolve()),
        imgsz=640,
        epochs=20,
        batch=8,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        seed=42,
        optimizer="AdamW",
        lr0=0.0003,
        project=str(Path("runs/gpd").resolve()),
        name="finetune_001",
        plots=True,
    )
