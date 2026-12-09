import argparse
import csv
from pathlib import Path
import time
import cv2
import numpy as np

SIZE = 640
CONF = 0.25  # replace with validated threshold
NMS = 0.5


def preprocess(frame):
    h, w = frame.shape[:2]
    r = min(SIZE / w, SIZE / h)
    nw, nh = round(w * r), round(h * r)
    resized = cv2.resize(frame, (nw, nh))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    padded[top : top + nh, left : left + nw] = resized
    x = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, (nw / w, nh / h, left, top)


def decode(raw, meta, shape, confidence=CONF, nms=NMS):
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 5:
        raise ValueError(f"Unexpected one-class YOLOv8 output: {raw.shape}")
    h, w = shape[:2]
    sx, sy, left, top = meta
    boxes, scores = [], []
    for cx, cy, bw, bh, score in raw[0].T:
        if (
            not np.isfinite([cx, cy, bw, bh, score]).all()
            or not confidence <= score <= 1
        ):
            continue
        x1 = max(0, min(w, (cx - bw / 2 - left) / sx))
        y1 = max(0, min(h, (cy - bh / 2 - top) / sy))
        x2 = max(0, min(w, (cx + bw / 2 - left) / sx))
        y2 = max(0, min(h, (cy + bh / 2 - top) / sy))
        if x2 > x1 and y2 > y1:
            boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
            scores.append(float(score))
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, confidence, nms)
    result = []
    for i in np.asarray(keep).reshape(-1):
        x, y, bw, bh = boxes[int(i)]
        result.append(
            {
                "class_id": 0,
                "label": "game_piece",
                "confidence": scores[int(i)],
                "xyxy": [x, y, x + bw, y + bh],
            }
        )
    return result


def predict(session, input_name, frame, args):
    tensor, meta = preprocess(frame)
    raw = session.run(None, {input_name: tensor})[0]
    return decode(raw, meta, frame.shape, args.confidence, args.nms)


def benchmark_video(session, input_name, args):
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    samples = []
    try:
        for index in range(5 + args.frames):
            start = time.perf_counter()
            ok, frame = capture.read()
            decoded = time.perf_counter()
            if not ok:
                break
            detections = predict(session, input_name, frame, args)
            end = time.perf_counter()
            if index >= 5:
                samples.append(
                    (
                        index,
                        (decoded - start) * 1000,
                        (end - decoded) * 1000,
                        len(detections),
                    )
                )
    finally:
        capture.release()
    if not samples:
        raise RuntimeError("Video ended before a frame could be measured after warm-up")
    with open("onnx_benchmark.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "decode_ms", "pipeline_ms", "detections"])
        writer.writerows(samples)
    latencies = np.array([sample[2] for sample in samples])
    print("Measured frames:", len(samples))
    print(
        "Mean / median / P95 pipeline ms:",
        latencies.mean(),
        np.median(latencies),
        np.percentile(latencies, 95),
    )
    print("Pipeline FPS:", 1000 / latencies.mean())


def main():
    parser = argparse.ArgumentParser(
        description="Check a fixed 640px single-class YOLOv8 ONNX export."
    )
    parser.add_argument("--model", type=Path, default=Path("best.onnx"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path, default=Path("field.jpg"))
    inputs.add_argument(
        "--video", type=Path, help="Benchmark video frames after five warm-up frames"
    )
    parser.add_argument(
        "--frames", type=int, default=100, help="Maximum measured video frames"
    )
    parser.add_argument("--confidence", type=float, default=CONF)
    parser.add_argument("--nms", type=float, default=NMS)
    args = parser.parse_args()
    if args.frames < 1 or not (0 <= args.confidence <= 1 and 0 <= args.nms <= 1):
        parser.error("Use positive frame counts and thresholds between zero and one")

    import onnxruntime as ort

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    if args.video:
        benchmark_video(session, name, args)
        return
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise RuntimeError(f"Cannot read {args.image}")
    tensor, _ = preprocess(frame)
    for _ in range(5):
        session.run(None, {name: tensor})
    start = time.perf_counter()
    detections = predict(session, name, frame, args)
    print("Pipeline ms:", (time.perf_counter() - start) * 1000)
    print(detections)
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["xyxy"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if not cv2.imwrite("jetson_prediction.jpg", frame):
        raise OSError("Cannot write jetson_prediction.jpg")


if __name__ == "__main__":
    main()
