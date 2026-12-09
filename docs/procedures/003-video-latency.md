# 003 — Benchmark DINOv2 and SAM on match footage

1. Activate the [model environment](002-model-setup.md). Place a match recording at `data/videos/match.mp4`. Include moving robots, empty scenes and partially visible pieces. Keep scouting and onboard viewpoints in separate runs.
2. Run `python -m gpd.vision.benchmark`. The first five frames warm up the models. Supply at least 105 readable frames for the full 100-frame sample.
3. Open `outputs/benchmark.csv`. Each row gives the frame index, decode and color conversion time, DINO time, SAM time, and the combined model time in milliseconds. SAM uses the image center as a fixed point prompt. The combined time includes model preprocessing and postprocessing and excludes video decoding.
4. Record the sample count, mean, median, P95 and effective pipeline FPS, together with CPU/GPU, RAM, software versions, video source and resolution. Archive the CSV before running another configuration. Plot successive frame times to inspect spikes.

For a sequential pipeline, FPS is `1000 / mean_ms`. At a known robot speed, `speed × latency_seconds` gives the distance travelled during processing. Use measurements from the intended hardware when evaluating the provisional 10 FPS target.

[Source log 003](../../logs/003%20%E2%80%94%20Evaluating%20Vision%20Transformer%20Latency%20on%20FRC%2042c2967ea97a818bb8d6f595a7a46d2f.md)
