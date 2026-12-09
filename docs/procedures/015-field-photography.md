# 015 — Capture and catalog field photographs

1. Record the season, game piece, field, camera model, lens, resolution, height, tilt, lighting, exposure, dataset version and candidate checkpoint. Use the intended camera position where possible. Label sessions from different cameras distinctly.
2. Plan scenes across measured distances, bearings, orientations, occlusion, lighting and object counts. Include empty scenes with similar-looking distractors. Define the points used to measure distance and change one condition at a time when comparing scenes.
3. Use a USB camera and a desktop OpenCV installation with window support. Substitute the actual session, condition and distance in the example command. Use `--camera` to choose a device other than camera 0.

```sh
python -m gpd.data.capture_field --session field_session_01 --condition single_clear_center --distance-m 2.0
```

4. Press Space to save a raw image and `q` to exit. Restart with updated condition metadata when the setup changes. Each session has a `manifest.csv` under `data/field_raw/` with UTC times, conditions, distances and image dimensions. For phone captures, keep the originals and record equivalent metadata.
5. Run `python -m gpd.data.summarize_field` and review counts by session and condition. Inspect originals for duplicate views, incorrect metadata, unusable exposure or blur, and retain realistic difficult scenes. Make edits on copies.
6. Assign entire sessions to training, validation or a held-out field test. Follow the [annotation policy](006-prepare-dataset.md) and [audit](007-audit-and-plan.md), then record split counts, object counts and dataset version. Compare baseline and field-enhanced training on the same independent field test, with fixed initialization, budget, image size and threshold-selection procedure.

[Source log 015](../../logs/015%20%E2%80%94%20Field%20Photography%20and%20Original%20Game%20Piece%20Da%2042c2967ea97a81d3b34ce400a599fcdc.md)
