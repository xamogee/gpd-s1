# 011 — Review a candidate and its detection contract

1. Assemble the dataset version, class map, split manifest, checkpoint hash, training arguments, curves, validation metrics, measured latency and hardware. Include five successful and five unsuccessful detections if available. Mark missing evidence explicitly.
2. Run `python -m gpd.deployment.detection_contract` with standard Python. It checks a valid example box, its center and an out-of-range confidence. [detection.example.json](../../examples/detection.example.json) illustrates a frame with class 0, a `game_piece` label, confidence and original-image pixel coordinates in `xyxy` order.
3. With actual predictions, check that boxes have finite ordered coordinates inside the frame and that confidence is between 0 and 1. Retain the capture timestamp and frame dimensions. An empty frame should yield an empty detection list. Verify clocks before using timestamps across devices.
4. Review session overlap, distant-piece recall, false positives on negatives, unfamiliar backgrounds, P95 latency, and scaled coordinates. Record each actual decision, its rationale and a test that would verify it.
5. Copy [release.example.yaml](../../examples/release.example.yaml) alongside the candidate weights. Fill in its hash, dataset version, class map, input size and validated confidence/NMS settings. Keep fixed images and predictions for desktop-to-device comparisons.

[Source log 011](../../logs/011%20%E2%80%94%20Virtual%20Mentorship%20Review%20and%20Refinement%20of%20%2042c2967ea97a817f9952f2accf3c54a0.md)
