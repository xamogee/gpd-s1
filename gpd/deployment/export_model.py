from ultralytics import YOLO


def main():
    model = YOLO("runs/gpd/baseline_001/weights/best.pt")
    path = model.export(
        format="onnx",
        imgsz=640,
        batch=1,
        dynamic=False,
        opset=12,
        simplify=False,
        nms=False,
    )
    print(path)


if __name__ == "__main__":
    main()
