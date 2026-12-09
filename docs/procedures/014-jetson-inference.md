# 014 — Compare desktop and Jetson inference

## Identify the board and runtime

On the Jetson, record the board model, power mode and the output of these commands. Check each import separately so a failure identifies the affected package.

```sh
uname -m
cat /etc/os-release
cat /etc/nv_tegra_release
python3 --version
which python3
free -h
df -h
dpkg-query -W 'nvidia-l4t*' 'libnvinfer*'
python3 -m pip --version
python3 -m pip list
python3 -m pip check
python3 -c "import cv2; print(cv2.__version__)"
python3 -c "import numpy; print(numpy.__version__)"
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

Select packages built for the installed ARM64 Python and JetPack stack. Capture the first failing library or unsupported operator.

## Export and check one image

1. On the desktop, activate the detector environment, then install `onnx` and `onnxruntime`. Run `python -m gpd.deployment.export_model` and `python -m gpd.deployment.inspect_onnx`. The example exports `runs/gpd/baseline_001/weights/best.pt` at 640 × 640, fixed batch 1, opset 12, with external NMS. Check the actual output shape. The decoder expects `[1, 5, N]` with four center-format coordinates and one class score per candidate.
2. Run the command below on a reference image. It saves `jetson_prediction.jpg` and prints original-image boxes and scores. Pass the candidate's validated `--confidence` and `--nms` values on both machines. Compare with the trained desktop model on the same image, including letterboxing and coordinates.

```sh
python -m gpd.deployment.infer_onnx --model runs/gpd/baseline_001/weights/best.onnx --image data/images/field.jpg
python -m gpd.detector.checkpoint_hash runs/gpd/baseline_001/weights/best.onnx
```

3. Create `~/gpd` on the Jetson. Copy the exported `best.onnx`, the reference `field.jpg` and the standalone script [infer_onnx.py](../../gpd/deployment/infer_onnx.py) into that directory, for example with `scp` to the board's SSH account. In that directory, compare `sha256sum best.onnx` with the desktop hash. With compatible ONNX Runtime, OpenCV and NumPy installed, run `python3 infer_onnx.py`. Check detections on both positive and empty reference frames.

## Measure sustained operation

On the board, run `tegrastats --interval 1000` while processing a real clip in another terminal. Supply at least 105 readable frames for five warm-up and 100 measured frames.

```sh
python3 infer_onnx.py --video match.mp4 --frames 100
```

Keep `onnx_benchmark.csv` and the console summary for each runtime. The CSV separates video decoding from preprocessing, inference and postprocessing. Record mean, median and P95 latency, effective FPS, temperature, peak RAM, runtime version and power mode.

For a compatible TensorRT installation, inspect `/usr/src/tensorrt/bin/trtexec --help` before using its local flags. The logged fixed-shape example is `trtexec --onnx=best.onnx --saveEngine=best_fp16.engine --fp16`. Build the engine on the intended board. Compare engine outputs and end-to-end timing with the CPU reference using a wrapper for that TensorRT version. Engine timing alone covers only part of the pipeline. For robot integration, verify empty-frame handling, expiry of stale detections and sustained timing with the drivetrain disabled.

[Source log 014](../../logs/014%20%E2%80%94%20Resolving%20Jetson%20Nano%20Dependencies%20and%20Testi%2042c2967ea97a812fa851dcf3bf823425.md)
