"""Unified multihead perception pipeline combining detection, depth, metric scale, and DINOv2 segmentation.

Heads:
1. Detection/classification head: trained YOLOv8n (`game_piece`, 5.91 in sphere).
2. Relative depth head: Depth-Anything-V2-Small (relative inverse depth).
3. Metric scale head (`MetricScaleHead`): fuses 5.91 in classified detections with
   relative inverse depth + camera intrinsics to recover 3D sphere coordinates and
   per-frame metric depth (`z_m = 1 / (scale * relative_inverse_depth + shift)`).
4. Optional DINOv2 semantic segmentation head (`Dinov2SemanticSegmenter`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from gpd.vision.metric_head import Camera, MetricScaleHead, detections_from_prediction


class MultiHeadPerception:
    """Orchestrates classifier/detector, depth, metric-scale fusion, and optional DINOv2 segmentation."""

    def __init__(
        self,
        detector_weights: str | Path = "runs/gpd/baseline_001/weights/best.pt",
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        diameter_in: float = 5.91,
        det_conf: float = 0.25,
        det_iou: float = 0.5,
        metric_conf: float = 0.5,
        min_diameter_px: float = 12.0,
        seg_checkpoint: str | Path | None = None,
        seg_backbone_size: str = "small",
        seg_dataset: str = "game_piece",
        device: str = "cpu",
    ):
        self.detector_weights = Path(detector_weights)
        self.depth_model_id = depth_model_id
        self.det_conf = det_conf
        self.det_iou = det_iou
        self.device = device
        self.metric_head = MetricScaleHead(
            diameter_in=diameter_in,
            confidence=metric_conf,
            min_diameter_px=min_diameter_px,
        )
        self.seg_checkpoint = Path(seg_checkpoint) if seg_checkpoint is not None else None
        self.seg_backbone_size = seg_backbone_size
        self.seg_dataset = seg_dataset

        self._detector = None
        self._depth_pipe = None
        self._segmenter = None

    def _get_detector(self):
        if self._detector is None:
            from ultralytics import YOLO

            self._detector = YOLO(str(self.detector_weights))
        return self._detector

    def _get_depth_pipeline(self):
        if self._depth_pipe is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

            processor = model = None
            local_cache = Path("outputs/huggingface/hub")
            cache_candidates = [str(local_cache)] if local_cache.exists() else []
            cache_candidates.append(None)
            for cache_dir in cache_candidates:
                try:
                    kwargs = {"local_files_only": True}
                    if cache_dir is not None:
                        kwargs["cache_dir"] = cache_dir
                    processor = AutoImageProcessor.from_pretrained(self.depth_model_id, **kwargs)
                    model = AutoModelForDepthEstimation.from_pretrained(
                        self.depth_model_id, **kwargs
                    )
                    break
                except OSError:
                    continue
            if processor is None or model is None:
                processor = AutoImageProcessor.from_pretrained(self.depth_model_id)
                model = AutoModelForDepthEstimation.from_pretrained(self.depth_model_id)
            pipe_device = 0 if self.device == "cuda" else -1
            self._depth_pipe = pipeline(
                "depth-estimation", model=model, image_processor=processor, device=pipe_device
            )
        return self._depth_pipe

    def _get_segmenter(self):
        if self.seg_checkpoint is None:
            return None
        if self._segmenter is None:
            from gpd.vision.dinov2_segmentation import Dinov2SemanticSegmenter

            self._segmenter = Dinov2SemanticSegmenter.from_checkpoint(
                self.seg_checkpoint,
                backbone_size=self.seg_backbone_size,
                dataset=self.seg_dataset,
                device=self.device,
                local_files_only=True,
            )
        return self._segmenter

    def detect(self, image_path: str | Path) -> list[dict]:
        detector = self._get_detector()
        results = detector.predict(
            source=str(image_path),
            imgsz=640,
            conf=self.det_conf,
            iou=self.det_iou,
            device=self.device,
            verbose=False,
        )
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().tolist()
        scores = r.boxes.conf.cpu().tolist()
        classes = r.boxes.cls.cpu().int().tolist()
        return [
            {"xyxy": b, "confidence": float(s), "class_id": int(c)}
            for b, s, c in zip(boxes, scores, classes)
        ]

    def estimate_relative_depth(self, image: Image.Image) -> np.ndarray:
        upright = ImageOps.exif_transpose(image).convert("RGB")
        depth_pipe = self._get_depth_pipeline()
        out = depth_pipe(upright)
        raw = out["predicted_depth"].detach().cpu().numpy().squeeze()
        if raw.shape != (upright.height, upright.width):
            raw = cv2.resize(raw, (upright.width, upright.height), interpolation=cv2.INTER_LINEAR)
        return raw.astype(np.float32)

    def fuse(
        self,
        detections: list[dict],
        relative_depth: np.ndarray,
        camera: Camera | None,
        return_metric_depth: bool = True,
    ) -> dict:
        fused = self.metric_head(detections, relative_depth, camera)
        metric_map = None
        if return_metric_depth and fused["depth_fit"].get("status") == "estimated":
            metric_map = self.metric_head.metric_depth(relative_depth, fused["depth_fit"])
            valid = np.isfinite(metric_map)
            fused["metric_depth_stats_m"] = {
                "valid_fraction": round(float(valid.mean()), 4),
                "min_m": round(float(np.nanmin(metric_map)), 4) if valid.any() else None,
                "median_m": round(float(np.nanmedian(metric_map)), 4) if valid.any() else None,
                "max_m": round(float(np.nanmax(metric_map)), 4) if valid.any() else None,
            }
        else:
            fused["metric_depth_stats_m"] = None
        return {"result": fused, "metric_depth": metric_map}

    def predict(
        self,
        image_path: str | Path,
        camera: Camera | None = None,
        use_exif_camera: bool = True,
        seg_short_side: int = 518,
    ) -> dict:
        image_path = Path(image_path)
        t0 = time.perf_counter()
        if camera is None and use_exif_camera:
            camera = Camera.from_exif(image_path)

        detections = self.detect(image_path)
        with Image.open(image_path) as raw_img:
            relative_depth = self.estimate_relative_depth(raw_img)
            fused_bundle = self.fuse(detections, relative_depth, camera, return_metric_depth=True)

            seg_output = None
            segmenter = self._get_segmenter()
            if segmenter is not None:
                seg_output = segmenter.predict(raw_img, short_side=seg_short_side)

        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "image": str(image_path),
            "metric": fused_bundle["result"],
            "metric_depth": fused_bundle["metric_depth"],
            "relative_depth": relative_depth,
            "segmentation": seg_output,
            "seconds": elapsed,
        }


def render_metric_overlay(image_path: str | Path, metric_result: dict) -> Image.Image:
    """Draw classified game-piece boxes annotated with 3D metric range and depth-fit status."""
    with Image.open(image_path) as raw:
        rgb = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 450)
    font_scale = max(0.6, min(h, w) / 1400.0)

    for det in metric_result["detections"]:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        if det["status"] == "estimated":
            color = (0, 220, 80) if det.get("used_for_depth_fit") else (0, 180, 255)
            z_m = det["center_z_m"]
            r_m = det["center_range_m"]
            label = f"Z={z_m:.2f}m R={r_m:.2f}m ({det['confidence']:.2f})"
        else:
            color = (220, 80, 60)
            label = f"rej:{det.get('reason', '?')} ({det['confidence']:.2f})"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            canvas,
            label,
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness),
            cv2.LINE_AA,
        )

    fit = metric_result["depth_fit"]
    if fit["status"] == "estimated":
        banner = (
            f"Metric Depth Fit: scale={fit['scale']:.4f} shift={fit['shift']:.4f} "
            f"inliers={fit['inlier_count']}/{fit['anchor_count']} "
            f"rmse={fit['anchor_relative_inverse_depth_rmse']:.3f}"
        )
    else:
        banner = f"Metric Depth Fit: {fit['status']}"
    cv2.rectangle(canvas, (0, 0), (w, int(48 * font_scale + 16)), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (16, int(34 * font_scale + 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        max(1, thickness),
        cv2.LINE_AA,
    )
    return Image.fromarray(canvas, mode="RGB")


def render_metric_depth_png(metric_depth: np.ndarray) -> Image.Image:
    """Colorize valid metric depth pixels (near=bright/warm, invalid=dark gray)."""
    valid = np.isfinite(metric_depth) & (metric_depth > 0)
    vis = np.full((*metric_depth.shape, 3), 32, dtype=np.uint8)
    if not valid.any():
        return Image.fromarray(vis, mode="RGB")
    vals = metric_depth[valid]
    lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    if hi <= lo:
        hi = lo + 1e-3
    norm = np.clip((hi - metric_depth) / (hi - lo), 0.0, 1.0)
    u8 = (np.where(valid, norm, 0.0) * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    vis[valid] = colored_rgb[valid]
    return Image.fromarray(vis, mode="RGB")


def fuse_saved_outputs(
    predictions_json: str | Path,
    depth_dir: str | Path,
    output_dir: str | Path,
    diameter_in: float = 5.91,
    confidence: float = 0.5,
    camera_json: str | Path | None = None,
    save_metric_npy: bool = True,
    save_visuals: bool = True,
) -> dict:
    """Fuse existing YOLO predictions.json and Depth-Anything *_depth.npy arrays."""
    preds = json.loads(Path(predictions_json).read_text())
    depth_dir = Path(depth_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_camera = Camera.from_json(camera_json) if camera_json else None
    pipeline = MultiHeadPerception(diameter_in=diameter_in, metric_conf=confidence)

    image_rows = []
    status_counts: dict[str, int] = {}
    estimated_objects = 0
    total_objects = 0

    for entry in preds:
        img_path = Path(entry["image"])
        stem = img_path.stem
        depth_path = depth_dir / f"{stem}_depth.npy"
        if not depth_path.exists():
            continue
        relative_depth = np.load(depth_path)
        camera = fixed_camera if fixed_camera is not None else Camera.from_exif(img_path)
        detections = detections_from_prediction(entry)
        bundle = pipeline.fuse(detections, relative_depth, camera, return_metric_depth=True)
        res = bundle["result"]
        metric_map = bundle["metric_depth"]

        fit_status = res["depth_fit"]["status"]
        status_counts[fit_status] = status_counts.get(fit_status, 0) + 1
        total_objects += len(res["detections"])
        est_dets = [d for d in res["detections"] if d["status"] == "estimated"]
        estimated_objects += len(est_dets)

        metric_npy_name = None
        metric_png_name = None
        overlay_name = None
        if metric_map is not None:
            if save_metric_npy:
                metric_npy_name = f"{stem}_metric_depth_m.npy"
                np.save(out_dir / metric_npy_name, metric_map)
            if save_visuals:
                metric_png_name = f"{stem}_metric_depth.png"
                render_metric_depth_png(metric_map).save(out_dir / metric_png_name)
        if save_visuals and len(res["detections"]) > 0:
            overlay_name = f"{stem}_metric_overlay.jpg"
            render_metric_overlay(img_path, res).save(out_dir / overlay_name, quality=90)

        image_rows.append(
            {
                "image": str(img_path),
                "depth_map": str(depth_path),
                "camera": res["camera"],
                "depth_fit": res["depth_fit"],
                "metric_depth_stats_m": res["metric_depth_stats_m"],
                "metric_depth_npy": metric_npy_name,
                "metric_depth_png": metric_png_name,
                "overlay_jpg": overlay_name,
                "detection_count": len(res["detections"]),
                "estimated_detection_count": len(est_dets),
                "detections": res["detections"],
            }
        )

    summary = {
        "predictions_source": str(predictions_json),
        "depth_source": str(depth_dir),
        "target_diameter_in": diameter_in,
        "target_diameter_m": round(diameter_in * 0.0254, 6),
        "metric_confidence_threshold": confidence,
        "images_processed": len(image_rows),
        "total_detections": total_objects,
        "estimated_3d_detections": estimated_objects,
        "depth_fit_status_counts": status_counts,
        "images": image_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Unified multihead perception model (detector + depth + 5.91in metric scale + optional DINOv2 seg)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fuse = sub.add_parser(
        "fuse", help="Fuse saved YOLO predictions.json and Depth-Anything *_depth.npy maps."
    )
    p_fuse.add_argument("--predictions", required=True)
    p_fuse.add_argument("--depth-dir", required=True)
    p_fuse.add_argument("--output", required=True)
    p_fuse.add_argument("--diameter-in", type=float, default=5.91)
    p_fuse.add_argument("--confidence", type=float, default=0.5)
    p_fuse.add_argument("--camera-json", default=None)
    p_fuse.add_argument("--no-npy", action="store_true")
    p_fuse.add_argument("--no-visuals", action="store_true")

    p_infer = sub.add_parser(
        "infer", help="Run full live multihead inference on an image or directory."
    )
    p_infer.add_argument("--source", required=True)
    p_infer.add_argument("--output", required=True)
    p_infer.add_argument("--weights", default="runs/gpd/baseline_001/weights/best.pt")
    p_infer.add_argument("--diameter-in", type=float, default=5.91)
    p_infer.add_argument("--det-conf", type=float, default=0.25)
    p_infer.add_argument("--metric-conf", type=float, default=0.5)
    p_infer.add_argument("--camera-json", default=None)
    p_infer.add_argument("--seg-checkpoint", default=None)
    p_infer.add_argument("--seg-dataset", default="game_piece")
    p_infer.add_argument("--limit", type=int, default=None)
    p_infer.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.command == "fuse":
        summary = fuse_saved_outputs(
            predictions_json=args.predictions,
            depth_dir=args.depth_dir,
            output_dir=args.output,
            diameter_in=args.diameter_in,
            confidence=args.confidence,
            camera_json=args.camera_json,
            save_metric_npy=not args.no_npy,
            save_visuals=not args.no_visuals,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=2))
        return

    model = MultiHeadPerception(
        detector_weights=args.weights,
        diameter_in=args.diameter_in,
        det_conf=args.det_conf,
        metric_conf=args.metric_conf,
        seg_checkpoint=args.seg_checkpoint,
        seg_dataset=args.seg_dataset,
        device=args.device,
    )
    fixed_camera = Camera.from_json(args.camera_json) if args.camera_json else None

    source = Path(args.source)
    images = (
        sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if source.is_dir()
        else [source]
    )
    if args.limit is not None:
        images = images[: args.limit]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_path in images:
        out = model.predict(img_path, camera=fixed_camera)
        stem = img_path.stem
        render_metric_overlay(img_path, out["metric"]).save(
            out_dir / f"{stem}_metric_overlay.jpg", quality=90
        )
        if out["metric_depth"] is not None:
            np.save(out_dir / f"{stem}_metric_depth_m.npy", out["metric_depth"])
            render_metric_depth_png(out["metric_depth"]).save(
                out_dir / f"{stem}_metric_depth.png"
            )
        seg_meta = None
        if out["segmentation"] is not None:
            from gpd.vision.dinov2_segmentation import render_segmentation

            seg_map = out["segmentation"]["class_map"]
            np.save(out_dir / f"{stem}_seg.npy", seg_map)
            with Image.open(img_path) as im:
                render_segmentation(seg_map, dataset=args.seg_dataset, image=im).save(
                    out_dir / f"{stem}_seg_overlay.jpg", quality=90
                )
            fg_ratio = float((seg_map > 0).mean())
            seg_meta = {"foreground_ratio": round(fg_ratio, 4)}

        rows.append(
            {
                "image": str(img_path),
                "depth_fit": out["metric"]["depth_fit"],
                "metric_depth_stats_m": out["metric"]["metric_depth_stats_m"],
                "detection_count": len(out["metric"]["detections"]),
                "segmentation": seg_meta,
                "seconds": out["seconds"],
            }
        )

    summary = {"source": str(source), "images_processed": len(rows), "images": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

