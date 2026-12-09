# 007 — Audit the YOLO export and plan a baseline

1. Start with the [versioned export](006-prepare-dataset.md). Open its `dataset/data.yaml`, set `path` to the absolute path of your local `dataset` directory, and verify the split paths and class ID 0. Use [data.example.yaml](../../examples/data.example.yaml) as a template if the export has no configuration.
2. In an environment with OpenCV, run `python -m gpd.data.audit_dataset`. It prints image, object and negative counts for each split and exits unsuccessfully on empty splits, unreadable images, missing or malformed labels, or exact cross-split duplicates. Each image needs a same-stem label in its split. Inspect the actual image before accepting an empty label.
3. Review session IDs for overlap and inspect representative boxes visually. File hashes identify byte-identical images. Adjacent or recompressed frames still require a provenance check.
4. Copy [baseline.example.yaml](../../examples/baseline.example.yaml) to an experiment record. Fill in the dataset version, manifest or digest, split counts and hardware. Install and check the [desktop detector environment](008-detector-environment.md). Save its package versions with the record.

Compare candidates on the same split, image size and hardware. The planned smoke run uses one epoch and batch 4. The baseline starts from the same pretrained YOLOv8n checkpoint with 640-pixel input, batch 8, up to 50 epochs and seed 42. Training is covered in [entry 009](009-train-baseline.md).

[Source log 007](../../logs/007%20%E2%80%94%20Researching%20Transformer-Based%20Detection%20and%20%2042c2967ea97a81baba51d4bf16833db4.md)
