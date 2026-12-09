# 008 — Inspect the detector and its prediction heads

Save the active environment's package list, then create a dedicated desktop environment for detector training.

```sh
python -m pip freeze > requirements_before.txt
python -m venv .venv-detector
source .venv-detector/bin/activate
python -m pip install torch torchvision
python -m pip install ultralytics opencv-python pyyaml
python -m pip check
python -m pip freeze > detector_requirements.txt
yolo checks
```

On Windows, activate with `.\.venv-detector\Scripts\Activate.ps1`. Choose the PyTorch build for the desktop CPU or GPU.

1. Run `python -m gpd.detector.check_env`. Record the interpreter, library versions, CUDA build and device availability. When CUDA is available the script also performs a small GPU matrix operation.
2. Run `python -m gpd.detector.inspect_detector` with `yolov8n.pt` available locally or downloadable. Save the detection head type, parameter count, strides and branch tensor shapes from a dummy 640 × 640 input. Branch names depend on the installed version. [Detection head diagram](../diagrams/detection_heads.mmd)
3. Run `python -m gpd.detector.two_head_demo`. It prints synthetic classification loss, box loss and the shared backbone gradient norm. Only positive samples contribute to the box loss.
4. If a check fails, record the first import or operator error and verify the interpreter, wheel architecture and torch/torchvision versions. Before training, confirm the [dataset audit](007-audit-and-plan.md) passes.

[Source log 008](../../logs/008%20%E2%80%94%20Updating%20Dependencies%20and%20Experimenting%20with%2042c2967ea97a811d9a7dc241c0600d76.md)
