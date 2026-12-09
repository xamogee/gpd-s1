from ultralytics import YOLO

if __name__ == "__main__":
    YOLO("runs/gpd/baseline_001/weights/last.pt").train(resume=True)
