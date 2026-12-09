# 006 — Collect and label a single-class game-piece dataset

1. Create an object-detection project in Roboflow with a bounding-box class named `game_piece`. Record the season, physical object, image sources, recording IDs and session IDs. [Supervised training diagram](../diagrams/training_pipeline.mmd)
2. With OpenCV installed, place a recording at `data/videos/match.mp4` and run `python -m gpd.data.extract_frames`. It samples roughly one frame per second into `data/extracted/match_01/`. For another recording, change the source and output names in the script so each frame retains its provenance.
3. Review the frames for redundant scenes and coverage of distance, angle, illumination, motion, occlusion, empty scenes and multiple pieces. Draw one tight box around the visible extent of each recognizable piece. Use an explicitly empty label for each confirmed negative. Set ambiguous scenes aside for review.
4. Assign whole matches or capture sessions to splits before augmentation. The suggested 70/20/10 proportions are planning targets. Reserve test scenes for final evaluation. Apply physically plausible brightness, flip or small rotation changes to training examples.
5. Version the annotations and export in YOLO detection format with `train`, `valid` and `test` under `dataset/`. Each split has `images/` and `labels/`. Each text row is `class_id x_center y_center width height` with normalized coordinates. Record resize and augmentation settings.

Check the class map and paths against the export, then follow the [dataset audit](007-audit-and-plan.md).

[Source log 006](../../logs/006%20%E2%80%94%20Investigating%20Roboflow%20for%20Specialized%20FRC%20G%2042c2967ea97a8188b28fe3c692960c5d.md)
