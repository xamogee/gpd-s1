# 012 — Stage and audit an external dataset

1. Identify the FRC season and the physical piece. Search GitHub and Kaggle for its name with terms such as `YOLO annotations` or `object detection dataset`. For each candidate, record the URL, version or commit, license, camera view, annotation format, class names, negatives and overlap with existing recordings.
2. Download a reviewed candidate to `data/external/candidate_a/` using its documented method. For a Git checkout, record `git -C data/external/candidate_a rev-parse HEAD`. Preserve the original license and labels.
3. Check its class map and annotation coverage. For five-field YOLO detection labels, run `python -m gpd.data.remap_labels --source-id ID` with the verified integer in place of `ID`. Defaults are `data/external/candidate_a/labels` for input and `data/staging/candidate_a/labels` for output. Use `--source` and `--dest` for a different layout or a fresh staging version. Nested split paths are preserved. Review every newly empty label against its image.
4. Run `python -m gpd.data.find_duplicates` to list exact image duplicates under `dataset/` and `data/external/`. Use recording metadata and visual review to catch near-duplicates or re-encodings. Keep one recording or session in one split.
5. If accepted, add the reviewed images to training in a new dataset version and run the [audit](007-audit-and-plan.md). Compare with the original model using fixed validation/test sets, initialization and training budget. Record mAP50–95, false positives per negative image and distant-piece recall.

[Source log 012](../../logs/012%20%E2%80%94%20Finding%20and%20Auditing%20External%20Datasets%20on%20Gi%2042c2967ea97a81bea457c912f1a6086f.md)
