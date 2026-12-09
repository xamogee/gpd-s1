from pathlib import Path
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    result = model.val(
        data=str(Path("dataset/data.yaml").resolve()),
        split="val",
        imgsz=640,
        batch=4,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        plots=True,
        project=str(Path("runs/gpd").resolve()),
        name="validation_baseline",
    )
    print("Precision:", result.box.mp)
    print("Recall:", result.box.mr)
    print("mAP50:", result.box.map50)
    print("mAP50-95:", result.box.map)
