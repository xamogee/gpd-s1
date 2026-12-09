# 010 — Validate, inspect and fine-tune the detector

1. Activate the detector environment. Locate the [baseline run](009-train-baseline.md) and archive its `args.yaml`, `results.csv`, dataset version and checkpoint. Run `python -m gpd.detector.checkpoint_hash`, `python -m pip check` and `python -m gpd.data.audit_dataset`. The hash script takes an optional path for another checkpoint.
2. If training was interrupted, run `python -m gpd.detector.resume_training` to resume the trainer state from `last.pt`. For a completed run, proceed directly to validation with `best.pt`.
3. Run `python -m gpd.detector.validate_detector`. Record validation precision, recall, mAP50 and mAP50–95 and save the plots. Run `python -m gpd.detector.inspect_predictions` to save annotated images and `predictions.json` under `outputs/validation_predictions/`. Inspect distant, occluded and empty scenes. Check the annotations for each apparent error.
4. If an observed failure warrants further training, run `python -m gpd.detector.finetune`. This starts a new run from the baseline's `best.pt` with the logged example settings (AdamW, learning rate 0.0003, 20 epochs). Record the optimizer and other differences from the baseline's actual arguments.
5. To compare the fine-tune, point the validation and prediction scripts at its `best.pt` and archive each run's outputs separately. Use the same images and operating point. Compare false positives on empty scenes and latency along with the accuracy metrics. Select confidence and NMS thresholds on validation images and freeze them for final testing.

[Source log 010](../../logs/010%20%E2%80%94%20Training%20and%20Evaluating%20the%20Game%20Piece%20Detec%2042c2967ea97a8133a912f85f51a47579.md)
