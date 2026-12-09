# 014 — Resolving Jetson Nano Dependencies and Testing Onboard Inference

> **Reconstruction note:** The recorded activity is historical. The procedures, scripts, model choice and configuration here are reference examples; original code and results are not supplied. No measured outcomes have been invented.
> 

**Date:** November 7, 2026

**Duration:** 2 hours · Week of November 2 · Edge deployment and performance testing

## Objective

I worked on fixing dependencies on the Jetson Nano and testing the game piece detection model on it. This is a significant transition: the earlier desktop experiments evaluated model behavior under relatively flexible computational conditions, whereas a robot coprocessor must operate within limited memory, power, thermal and software constraints.

The original log does not specify which dependencies failed, the exact Jetson board revision, the inference runtime or measured performance. This reconstruction provides a diagnostic and deployment procedure without asserting a particular fix or successful frame rate.

## 1 — Identify the actual platform before installing anything

On the Jetson, run:

```bash
uname -m
cat /etc/os-release
cat /etc/nv_tegra_release
python3 --version
which python3
free -h
df -h
dpkg-query -W 'nvidia-l4t*' 'libnvinfer*' 2>/dev/null
```

Save this output in a deployment manifest. The original Jetson Nano and the Jetson Orin Nano are different products; software written for one may not work on the other. An original Jetson Nano generally uses the legacy JetPack 4/L4T R32 software stack, whereas newer Orin devices support later JetPack releases. Verify the actual hardware and installed stack rather than upgrading blindly.

## 2 — Isolate the dependency problem

```bash
python3 -m pip --version
python3 -m pip list
python3 -m pip check
python3 -c "import cv2; print(cv2.__version__)"
python3 -c "import numpy; print(numpy.__version__)"
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

Run each independently and capture errors. A missing package is not equivalent to an incompatible compiled package. An ARM64 device requires wheels built for ARM64 and for its installed Python and system libraries. Generic x86 CUDA wheels cannot simply be transferred from a desktop.

| Symptom | What to inspect |
| --- | --- |
| No matching distribution | Python version, aarch64 wheel availability |
| Illegal instruction or architecture mismatch | Package build architecture |
| CUDA unavailable | NVIDIA-provided torch build and JetPack compatibility |
| libnvinfer missing | TensorRT installation and library search path |
| Unsupported ONNX operator | Export opset and runtime/parser version |
| Out of memory | Image size, runtime memory, other processes |
| Camera capture failure | Video device permissions and OpenCV/GStreamer backend |

Use NVIDIA's JetPack archive and Jetson-specific installation guidance. Avoid replacing system Python or CUDA libraries in an attempt to force desktop requirements onto the board.

## 3 — Export a candidate on the desktop

If using the illustrative YOLOv8n model from previous entries, export the selected trained checkpoint, not the general-purpose initial weights. An ONNX export can simplify runtime isolation, but supported operators and opsets depend on the installed runtime.

```python
# export_model.py — run on the desktop
from ultralytics import YOLO

model = YOLO("runs/gpd/baseline_001/weights/best.pt")
path = model.export(
    format="onnx", imgsz=640,
    batch=1, dynamic=False,
    opset=12, simplify=False,
    nms=False
)
print(path)
```

The opset and input size are example starting points. Check the target runtime compatibility before committing to an export. Record model hash, class mapping, preprocessing, output tensor layout and confidence/NMS thresholds. If the original model is not YOLOv8, use its supported exporter instead.

Inspect the ONNX model on the desktop:

```bash
python -m pip install onnx onnxruntime
```

```python
import onnx
import onnxruntime as ort
p = "runs/gpd/baseline_001/weights/best.onnx"
onnx.checker.check_model(onnx.load(p))
s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
for x in s.get_inputs():
    print("Input", x.name, x.shape, x.type)
for x in s.get_outputs():
    print("Output", x.name, x.shape, x.type)
```

For a single-class, 640-pixel YOLOv8 export without embedded NMS, a typical output is [1,5,8400], containing four center-format box coordinates and one class score. Verify this from the actual model before using the example decoder below.

## 4 — Transfer the model and reference images

```bash
# On desktop; substitute the actual SSH account and address.
scp runs/gpd/baseline_001/weights/best.onnx user@JETSON_IP:~/gpd/
scp data/images/field.jpg user@JETSON_IP:~/gpd/
```

Create ~/gpd first on the target. Compare SHA-256 hashes before and after transfer. Transfer a small fixed set of reference images with known desktop predictions as well.

## 5 — Establish a portable ONNX baseline

The following code runs with a compatible ONNX Runtime installation, NumPy and OpenCV. CPU execution is a correctness baseline, not a claim of GPU acceleration or a recommendation that a legacy Nano necessarily supports a particular ORT wheel. If no compatible wheel exists, use NVIDIA's supported TensorRT route instead. Test the script on the desktop first.

```python
# infer_onnx.py
import time
import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640
CONF = 0.25  # replace with validated threshold
NMS = 0.5

def preprocess(frame):
    h,w = frame.shape[:2]
    r = min(SIZE/w,SIZE/h)
    nw,nh = round(w*r),round(h*r)
    resized = cv2.resize(frame,(nw,nh))
    left,top = (SIZE-nw)//2,(SIZE-nh)//2
    padded = np.full((SIZE,SIZE,3),114,dtype=np.uint8)
    padded[top:top+nh,left:left+nw] = resized
    x = cv2.cvtColor(padded,cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)/255.0
    return x,(nw/w,nh/h,left,top)

def decode(raw,meta,shape):
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 5:
        raise ValueError(f"Unexpected one-class YOLOv8 output: {raw.shape}")
    h,w = shape[:2]
    sx,sy,left,top = meta
    boxes, scores = [],[]
    for cx,cy,bw,bh,score in raw[0].T:
        if score < CONF:
            continue
        x1 = max(0,min(w,(cx-bw/2-left)/sx))
        y1 = max(0,min(h,(cy-bh/2-top)/sy))
        x2 = max(0,min(w,(cx+bw/2-left)/sx))
        y2 = max(0,min(h,(cy+bh/2-top)/sy))
        if x2>x1 and y2>y1:
            boxes.append([float(x1),float(y1),float(x2-x1),float(y2-y1)])
            scores.append(float(score))
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes,scores,CONF,NMS)
    result = []
    for i in np.asarray(keep).reshape(-1):
        x,y,bw,bh = boxes[int(i)]
        result.append({"class_id":0,"confidence":scores[int(i)],
                       "xyxy":[x,y,x+bw,y+bh]})
    return result

def main():
    session = ort.InferenceSession(
        "best.onnx",providers=["CPUExecutionProvider"])
    frame = cv2.imread("field.jpg")
    if frame is None:
        raise RuntimeError("field.jpg not found")
    name = session.get_inputs()[0].name
    x,meta = preprocess(frame)
    for _ in range(5):
        session.run(None,{name:x})
    t0 = time.perf_counter()
    x,meta = preprocess(frame)
    raw = session.run(None,{name:x})[0]
    detections = decode(raw,meta,frame.shape)
    print("Pipeline ms:",(time.perf_counter()-t0)*1000)
    print(detections)
    for d in detections:
        a,b,c,e = map(int,d["xyxy"])
        cv2.rectangle(frame,(a,b),(c,e),(0,255,0),2)
    cv2.imwrite("jetson_prediction.jpg",frame)

if __name__ == "__main__":
    main()
```

Run on the desktop and, where runtime support exists, on the Jetson. Compare coordinates, confidence and detection counts against the same checkpoint's desktop prediction. Differences near confidence and NMS boundaries are expected to some degree; significant coordinate shifts indicate a preprocessing or decoder mismatch.

## 6 — Investigate TensorRT acceleration

TensorRT can optimize supported models for NVIDIA hardware. Engines are sensitive to GPU architecture, TensorRT version and build settings. Build an engine on the intended target rather than assuming an engine generated on a different GPU will work.

```bash
# First locate the installed tool and inspect supported flags.
/usr/src/tensorrt/bin/trtexec --help

# Example for a compatible fixed-shape ONNX model:
# Check these flags against the installed version.
/usr/src/tensorrt/bin/trtexec \
  --onnx=best.onnx --saveEngine=best_fp16.engine --fp16
```

If the parser rejects the network, capture the first unsupported operator or error. Review export opset, dynamic shapes and plugin compatibility. Do not silently remove operators or accept output mismatches to make conversion succeed.

A TensorRT engine requires an inference wrapper with the version-appropriate buffer allocation and execution API, plus the same preprocessing and decoder verified above. trtexec is useful for engine-only timing; it does not measure the complete camera-to-detection pipeline. Actual runtime integration and numerical parity remain to be verified.

## 7 — Measure sustained operation

Run tegrastats during inference to monitor memory, GPU/CPU utilization and temperature.

```bash
tegrastats --interval 1000
```

In a separate terminal run a benchmark using actual video input, with a warm-up period and at least 100 measured frames. Include preprocessing, model execution and postprocessing in the timer; report camera capture latency separately. Record median and P95 latency as in Entry 003, along with device power mode, temperature, and peak RAM.

| Metric | Desktop reference | Nano CPU baseline | Nano accelerated |
| --- | --- | --- | --- |
| Runtime/version | — | — | — |
| Mean latency (ms) | — | — | — |
| P95 latency (ms) | — | — | — |
| Sustained FPS | — | — | — |
| Peak memory | — | — | — |
| Prediction parity | Reference | — | — |

## 8 — Define acceptance criteria and failure behavior

The model must identify the intended class, return original-image coordinates, correctly report empty frames, and sustain the required latency under realistic thermal conditions. The provisional 10 FPS floor from Entry 001 is a design target, not an achieved result. If the model cannot meet it, compare a lower resolution, smaller detector, or a more suitable coprocessor while keeping accuracy and latency tests consistent.

A live integration should drop stale frames rather than build an unbounded queue. A robot should not act on invalid or expired detections. Validate the perception output with the drivetrain disabled before integrating any autonomous control.

## Reflection

The Nano test is where software compatibility becomes as important as network accuracy. Version pinning, export parity and platform diagnostics are essential to make the detector portable. The log confirms that dependencies were addressed and the model was tested, but it does not establish which runtime succeeded or how fast it ran.

**Evidence to attach:** board model and JetPack version, exact error messages and resolved dependencies, checkpoint/engine hash, test image, prediction screenshot, tegrastats log and sustained benchmark CSV.

**Original activity reference:** Activity Log.pdf-4-1.pdf, page 1, week of November 2, Saturday: fixing dependencies on Jetson Nano and testing game piece detection model on it. Date inferred from weekday.

**Technical references:** [NVIDIA JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) · [TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/) · [Ultralytics export](https://docs.ultralytics.com/modes/export/).