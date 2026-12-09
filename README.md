# FRC game-piece detection

These files turn the 16 mentorship logs into experiments you can run from the project root. Entry 001 supplies the architecture diagram. Each later entry links to its procedure, source and implementation below.

Start with [entry 002](docs/procedures/002-model-setup.md) for the DINOv2/SAM experiments. For supervised detection, prepare the [dataset](docs/procedures/006-prepare-dataset.md) and the [desktop detector environment](docs/procedures/008-detector-environment.md). The angle calculation in entry 004 and the contract check in entry 011 run with standard Python.

The scripts and settings are reconstructions from the logs. Supply your own images, footage, annotations and trained weights at the paths in the relevant guide. Files containing `example` hold illustrative settings or rows. Measured results belong to the run that produced them.

## Project layout

| Location | Contents |
| --- | --- |
| [logs/](logs/) | Original mentorship entries in chronological order |
| [docs/procedures/](docs/procedures/) and [docs/diagrams/](docs/diagrams/) | Numbered instructions with current commands, and their Mermaid diagrams |
| [gpd/vision/](gpd/vision/) | DINOv2, SAM, depth, camera geometry and latency experiments |
| [gpd/data/](gpd/data/) | Frame extraction, field capture, label preparation and dataset audits |
| [gpd/detector/](gpd/detector/) | Training, checkpoint checks, validation and context testing |
| [gpd/deployment/](gpd/deployment/) | Detection output contract, ONNX export and Jetson inference |
| [examples/](examples/) | Sample configuration files, detection output and a challenge manifest |
| `data/` and `dataset/` | Source media and collection manifests in `data/`, exported YOLO splits in `dataset/` |
| `runs/` and `outputs/` | Training runs and checkpoints in `runs/`, experiment results in `outputs/` |

Run the desktop commands from this directory. For example, once the YOLO export is in `dataset/`, run its audit with the detector environment active.

```sh
python -m gpd.data.audit_dataset
```

## Log index

| Source log | Procedure | Code and examples |
| --- | --- | --- |
| [001](logs/001%20%E2%80%94%20Introduction%20to%20Vision%20Transformers%20and%20Robo%2042c2967ea97a81889f3ce4b54ee99e8a.md) | Proposed perception architecture (diagram) | [perception_pipeline.mmd](docs/diagrams/perception_pipeline.mmd) |
| [002](logs/002%20%E2%80%94%20Downloading%20and%20Experimenting%20with%20DINO%20and%20%2042c2967ea97a8143a5bce5c895ba8299.md) | [Run DINOv2 and Segment Anything on one image](docs/procedures/002-model-setup.md) | [models.py](gpd/vision/models.py), [test_dino.py](gpd/vision/test_dino.py), [test_sam.py](gpd/vision/test_sam.py) |
| [003](logs/003%20%E2%80%94%20Evaluating%20Vision%20Transformer%20Latency%20on%20FRC%2042c2967ea97a818bb8d6f595a7a46d2f.md) | [Benchmark DINOv2 and SAM on match footage](docs/procedures/003-video-latency.md) | [benchmark.py](gpd/vision/benchmark.py) |
| [004](logs/004%20%E2%80%94%20Observing%20Object%20State%20Detection%20Using%20Visio%2042c2967ea97a8147b7dcf2ea00d3c22d.md) | [Convert a bounding box to a horizontal bearing](docs/procedures/004-camera-angle.md) | [bounding_box_to_angle.py](gpd/vision/bounding_box_to_angle.py), [sensor_fusion.mmd](docs/diagrams/sensor_fusion.mmd) |
| [005](logs/005%20%E2%80%94%20Implementing%20a%20Basic%20DINO%20and%20SAM%20Object%20Per%2042c2967ea97a81d79519e723c930650a.md) | [Locate and segment a reference game piece](docs/procedures/005-reference-demo.md) | [demo.py](gpd/vision/demo.py), [dino_sam_pipeline.mmd](docs/diagrams/dino_sam_pipeline.mmd) |
| [006](logs/006%20%E2%80%94%20Investigating%20Roboflow%20for%20Specialized%20FRC%20G%2042c2967ea97a8188b28fe3c692960c5d.md) | [Collect and label a single-class game-piece dataset](docs/procedures/006-prepare-dataset.md) | [extract_frames.py](gpd/data/extract_frames.py), [training_pipeline.mmd](docs/diagrams/training_pipeline.mmd) |
| [007](logs/007%20%E2%80%94%20Researching%20Transformer-Based%20Detection%20and%20%2042c2967ea97a81baba51d4bf16833db4.md) | [Audit the YOLO export and plan a baseline](docs/procedures/007-audit-and-plan.md) | [audit_dataset.py](gpd/data/audit_dataset.py), [data.example.yaml](examples/data.example.yaml), [baseline.example.yaml](examples/baseline.example.yaml) |
| [008](logs/008%20%E2%80%94%20Updating%20Dependencies%20and%20Experimenting%20with%2042c2967ea97a811d9a7dc241c0600d76.md) | [Inspect the detector and its prediction heads](docs/procedures/008-detector-environment.md) | [check_env.py](gpd/detector/check_env.py), [inspect_detector.py](gpd/detector/inspect_detector.py), [two_head_demo.py](gpd/detector/two_head_demo.py), [detection_heads.mmd](docs/diagrams/detection_heads.mmd) |
| [009](logs/009%20%E2%80%94%20Researching%20Depth%20Anything%20and%20JPL%20Perceptio%2042c2967ea97a81b581a8ce62b46004b0.md) | [Train a detector and inspect relative depth](docs/procedures/009-train-baseline.md) | [depth_demo.py](gpd/vision/depth_demo.py), [train_baseline.py](gpd/detector/train_baseline.py) |
| [010](logs/010%20%E2%80%94%20Training%20and%20Evaluating%20the%20Game%20Piece%20Detec%2042c2967ea97a8133a912f85f51a47579.md) | [Validate, inspect and fine-tune the detector](docs/procedures/010-evaluate-detector.md) | [checkpoint_hash.py](gpd/detector/checkpoint_hash.py), [resume_training.py](gpd/detector/resume_training.py), [validate_detector.py](gpd/detector/validate_detector.py), [inspect_predictions.py](gpd/detector/inspect_predictions.py), [finetune.py](gpd/detector/finetune.py) |
| [011](logs/011%20%E2%80%94%20Virtual%20Mentorship%20Review%20and%20Refinement%20of%20%2042c2967ea97a817f9952f2accf3c54a0.md) | [Review a candidate and its detection contract](docs/procedures/011-review-candidate.md) | [detection_contract.py](gpd/deployment/detection_contract.py), [detection.example.json](examples/detection.example.json), [release.example.yaml](examples/release.example.yaml) |
| [012](logs/012%20%E2%80%94%20Finding%20and%20Auditing%20External%20Datasets%20on%20Gi%2042c2967ea97a81bea457c912f1a6086f.md) | [Stage and audit an external dataset](docs/procedures/012-external-datasets.md) | [remap_labels.py](gpd/data/remap_labels.py), [find_duplicates.py](gpd/data/find_duplicates.py) |
| [013](logs/013%20%E2%80%94%20Reviewing%20Vision%20Transformer%20Development%20wit%2042c2967ea97a81a482aafaa6aa046a30.md) | [Check transformer feature stability](docs/procedures/013-transformer-review.md) | [feature_stability.py](gpd/vision/feature_stability.py) |
| [014](logs/014%20%E2%80%94%20Resolving%20Jetson%20Nano%20Dependencies%20and%20Testi%2042c2967ea97a812fa851dcf3bf823425.md) | [Compare desktop and Jetson inference](docs/procedures/014-jetson-inference.md) | [export_model.py](gpd/deployment/export_model.py), [inspect_onnx.py](gpd/deployment/inspect_onnx.py), [infer_onnx.py](gpd/deployment/infer_onnx.py) |
| [015](logs/015%20%E2%80%94%20Field%20Photography%20and%20Original%20Game%20Piece%20Da%2042c2967ea97a81d3b34ce400a599fcdc.md) | [Capture and catalog field photographs](docs/procedures/015-field-photography.md) | [capture_field.py](gpd/data/capture_field.py), [summarize_field.py](gpd/data/summarize_field.py) |
| [016](logs/016%20%E2%80%94%20Out-of-Context%20Testing%20and%20Game%20Piece%20Genera%2042c2967ea97a81bd989dfc2a327c9706.md) | [Evaluate performance on and off the field](docs/procedures/016-context-challenge.md) | [evaluate_context.py](gpd/detector/evaluate_context.py), [context.example.yaml](examples/context.example.yaml), [context_manifest.example.csv](examples/context_manifest.example.csv) |
