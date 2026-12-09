# 005 — Locate and segment a reference game piece

1. Activate the [model environment](002-model-setup.md). Save a tight crop of a reference piece as `data/reference/game_piece.jpg` and a full field image as `data/images/field.jpg`.
2. Run `python -m gpd.vision.demo`. DINOv2 compares the mean reference patch embedding with every patch in a 16 × 16 target grid. The highest-scoring patch supplies a point in original-image coordinates for SAM. [Pipeline diagram](../diagrams/dino_sam_pipeline.mmd)
3. Inspect `outputs/similarity_heatmap.jpg`, `outputs/demo_mask.png` and `outputs/demo_detection.jpg` together. Compare the strongest patch, selected mask and enclosing box. Save the console score and prompt coordinates with each image set.
4. Repeat for an unobstructed piece, several pieces, a distant or occluded piece, motion blur, a similar-looking distractor and an empty field. Archive each run's outputs before the next run.

The default always selects one patch. Its cosine similarity measures agreement with the reference. If you calibrate a rejection threshold on separate labeled positives and negatives, pass it with `--min-similarity`. A rejected candidate produces an empty mask. Check the threshold on held-out images.

[Source log 005](../../logs/005%20%E2%80%94%20Implementing%20a%20Basic%20DINO%20and%20SAM%20Object%20Per%2042c2967ea97a81d79519e723c930650a.md)
