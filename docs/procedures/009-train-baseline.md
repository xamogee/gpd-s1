# 009 — Train a detector and inspect relative depth

1. Activate the [desktop detector environment](008-detector-environment.md). Use the verified `dataset/data.yaml` with its absolute dataset root. Run `python -m gpd.data.audit_dataset` and `python -m pip check`. Visually verify several boxes in each split.
2. Run `python -m gpd.detector.train_baseline`. It starts a one-epoch smoke run at batch 4, then a separately initialized baseline at batch 8, up to 50 epochs, patience 15 and seed 42. Both use `yolov8n.pt` and 640-pixel input. The script selects CUDA when available and otherwise uses CPU.
3. Record the trainer's actual save locations under `runs/gpd/`. For the first baseline, keep `baseline_001/args.yaml`, `results.csv`, plots, and `weights/best.pt` and `last.pt`. Entry 010 uses these paths. If the trainer creates a suffixed directory on a repeat run, point the later scripts at the intended run.
4. Compare losses, validation metrics and boxes against real annotations. If a run exhausts memory, record the changed batch size before trying it again.

For the independent depth experiment, activate the [Transformers environment](002-model-setup.md), place the image at `data/images/field.jpg` and run `python -m gpd.vision.depth_demo`. It saves raw relative depth to `outputs/relative_depth.npy` and a viewable map to `outputs/relative_depth.png`. With a fixed camera, compare median values inside a box at several measured distances to check ordering. The map has relative units.

[Source log 009](../../logs/009%20%E2%80%94%20Researching%20Depth%20Anything%20and%20JPL%20Perceptio%2042c2967ea97a81b581a8ce62b46004b0.md)
