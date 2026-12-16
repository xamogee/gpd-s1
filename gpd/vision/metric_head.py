"""Geometric fusion of game-piece boxes and relative inverse depth.

This is an inference head, not an additional trained neural-network layer.
All coordinates must describe the same upright, undistorted image.
"""

from dataclasses import asdict, dataclass
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


_EXIF_SUB_IFD = 0x8769
_EXIF_FOCAL_LENGTH_35MM = 41989
_FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    source: str = "calibration"

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera dimensions must be positive")
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("Camera parameters must be finite")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera focal lengths must be positive")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            source=str(data.get("source", "calibration")),
        )

    @classmethod
    def from_exif(cls, image_path):
        """Estimate approximate pinhole intrinsics from EXIF 35mm-equivalent focal length.

        Returns None when FocalLengthIn35mmFilm is absent or invalid.
        Prefer calibrated intrinsics (Camera.from_json) whenever available.
        """
        with Image.open(image_path) as raw:
            exif = raw.getexif()
            sub_ifd = exif.get_ifd(_EXIF_SUB_IFD) if exif else {}
            f35 = sub_ifd.get(_EXIF_FOCAL_LENGTH_35MM) if sub_ifd else None
            upright = ImageOps.exif_transpose(raw)
            width, height = upright.size
        if f35 is None:
            return None
        f35_val = float(f35)
        if not math.isfinite(f35_val) or f35_val <= 0:
            return None
        focal_px = math.hypot(width, height) * (f35_val / _FULL_FRAME_DIAG_MM)
        return cls(
            width=width,
            height=height,
            fx=focal_px,
            fy=focal_px,
            cx=width / 2.0,
            cy=height / 2.0,
            source="exif_35mm_equiv",
        )


def detections_from_prediction(record):
    """Normalize a saved predictions.json entry to MetricScaleHead detection dicts."""
    if isinstance(record, list):
        return record
    boxes = record.get("boxes_xyxy", record.get("boxes", []))
    scores = record.get("scores", [])
    classes = record.get("classes", [])
    return [
        {"xyxy": box, "confidence": float(score), "class_id": int(cls_id)}
        for box, score, cls_id in zip(boxes, scores, classes)
    ]


def sphere_center(box, camera, diameter_m):
    """Recover a sphere center from its four silhouette tangent planes.

    Unlike Z = f*D/p, this includes perspective for nearby/off-axis spheres.
    Horizontal and vertical estimates must agree for a tight sphere box.
    """
    x1, y1, x2, y2 = box
    left, right = (x1 - camera.cx) / camera.fx, (x2 - camera.cx) / camera.fx
    top, bottom = (y1 - camera.cy) / camera.fy, (y2 - camera.cy) / camera.fy
    radius = diameter_m / 2
    zx = radius * (math.hypot(1, left) + math.hypot(1, right)) / (right - left)
    zy = radius * (math.hypot(1, top) + math.hypot(1, bottom)) / (bottom - top)
    z = (zx + zy) / 2
    x = ((left + right) * z + radius * (math.hypot(1, left) - math.hypot(1, right))) / 2
    y = ((top + bottom) * z + radius * (math.hypot(1, top) - math.hypot(1, bottom))) / 2
    return np.array([x, y, z]), abs(zx - zy) / z


def fit_inverse_depth(anchors, tolerance=0.15):
    """Robustly fit 1/Z_surface = scale * relative_inverse_depth + shift.

    Require >=3 independent targets, distance spread and a positive slope.
    One target cannot identify both scale and shift. Parameters are per frame.
    """
    if len(anchors) < 3:
        return {"status": "insufficient_anchors", "required": 3, "available": len(anchors)}
    q = np.array([a["relative_inverse_depth"] for a in anchors], dtype=float)
    inv = np.array([a["surface_inverse_z_m"] for a in anchors], dtype=float)
    weights = np.array([a["confidence"] for a in anchors], dtype=float)
    if np.ptp(inv) / np.median(inv) < 0.15 or np.ptp(q) <= 1e-6:
        return {"status": "insufficient_depth_spread"}

    pairs = list(combinations(range(len(q)), 2))
    if len(pairs) > 256:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 256, dtype=int)]
    best, best_score = None, (-1, -math.inf)
    for i, j in pairs:
        if abs(q[j] - q[i]) <= 1e-6:
            continue
        scale = (inv[j] - inv[i]) / (q[j] - q[i])
        if scale <= 0:
            continue
        shift = inv[i] - scale * q[i]
        errors = np.abs(scale * q + shift - inv) / inv
        inliers = errors <= tolerance
        score = (int(inliers.sum()), -float(np.sum(errors[inliers])))
        if score > best_score:
            best, best_score = inliers, score
    if best is None or best.sum() < max(3, math.ceil(0.6 * len(q))):
        return {"status": "inconsistent_anchors"}

    # Center and normalize the independent variable to avoid ill-conditioning.
    for _ in range(3):
        if best.sum() < max(3, math.ceil(0.6 * len(q))):
            return {"status": "inconsistent_anchors"}
        if np.ptp(inv[best]) / np.median(inv[best]) < 0.15 or np.ptp(q[best]) <= 1e-6:
            return {"status": "insufficient_depth_spread"}
        origin, spread = float(np.mean(q[best])), float(np.ptp(q[best]))
        design = np.column_stack(((q[best] - origin) / spread, np.ones(best.sum())))
        w = np.sqrt(weights[best])
        coefficients = np.linalg.lstsq(design * w[:, None], inv[best] * w, rcond=None)[0]
        scale = float(coefficients[0] / spread)
        shift = float(coefficients[1] - scale * origin)
        errors = np.abs(scale * q + shift - inv) / inv
        updated = errors <= tolerance
        if np.array_equal(best, updated):
            break
        best = updated
    else:
        return {"status": "unstable_fit"}
    if scale <= 0:
        return {"status": "nonpositive_scale"}
    return {
        "status": "estimated",
        "formula": "z_m = 1 / (scale * relative_inverse_depth + shift)",
        "scale": scale,
        "shift": shift,
        "inlier_detection_indices": [anchors[i]["detection_index"] for i in np.flatnonzero(best)],
        "relative_inverse_depth_interval": [float(q[best].min()), float(q[best].max())],
        "anchor_relative_inverse_depth_rmse": float(np.sqrt(np.mean(errors[best] ** 2))),
        "anchor_count": len(anchors),
        "inlier_count": int(best.sum()),
    }


class MetricScaleHead:
    def __init__(self, diameter_in=5.91, confidence=0.5, min_diameter_px=12):
        if not math.isfinite(diameter_in) or diameter_in <= 0:
            raise ValueError("Diameter must be positive and finite")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        if not math.isfinite(min_diameter_px) or min_diameter_px <= 0:
            raise ValueError("Minimum pixel diameter must be positive and finite")
        self.diameter_m = diameter_in * 0.0254
        self.confidence = confidence
        self.min_diameter_px = min_diameter_px

    def __call__(self, detections, relative_depth, camera):
        if relative_depth.ndim != 2:
            raise ValueError("Expected a 2D raw relative-depth array, not a normalized PNG")
        height, width = relative_depth.shape
        if camera is not None and (width, height) != (camera.width, camera.height):
            raise ValueError("Camera calibration and depth map resolutions differ")
        rows, anchors = [], []
        for index, det in enumerate(detections):
            row = {**det, "detection_index": index, "status": "rejected", "center_xyz_m": None}
            rows.append(row)
            box = np.asarray(det["xyxy"], dtype=float)
            confidence = float(det["confidence"])
            if box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(confidence):
                row["reason"] = "invalid_detection"
                continue
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0 <= confidence <= 1):
                row["reason"] = "invalid_detection"
                continue
            if det["class_id"] != 0 or confidence < self.confidence:
                row["reason"] = "class_or_confidence"
                continue
            if min(x2 - x1, y2 - y1) < self.min_diameter_px:
                row["reason"] = "target_too_small"
                continue
            if min(x1, y1, width - x2, height - y2) <= 2:
                row["reason"] = "target_touches_image_edge"
                continue
            if camera is None:
                row["reason"] = "missing_camera_intrinsics"
                continue
            center, disagreement = sphere_center(box, camera, self.diameter_m)
            if disagreement > 0.25 or center[2] <= self.diameter_m / 2:
                row["reason"] = "inconsistent_sphere_silhouette"
                continue

            # Central 30% patch avoids the bounding-box background and silhouette.
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            rx, ry = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
            if any(
                j != index and other["class_id"] == 0 and other["confidence"] >= self.confidence
                and other["xyxy"][0] < cx + rx and other["xyxy"][2] > cx - rx
                and other["xyxy"][1] < cy + ry and other["xyxy"][3] > cy - ry
                for j, other in enumerate(detections)
            ):
                row["reason"] = "overlapping_target_center"
                continue
            left, right = max(0, int(cx - rx)), min(width, math.ceil(cx + rx))
            top, bottom = max(0, int(cy - ry)), min(height, math.ceil(cy + ry))
            ys, xs = np.mgrid[top:bottom, left:right]
            u, v = (xs - camera.cx) / camera.fx, (ys - camera.cy) / camera.fy
            ray_norm2 = u * u + v * v + 1
            dot = u * center[0] + v * center[1] + center[2]
            discriminant = dot * dot - ray_norm2 * (np.dot(center, center) - (self.diameter_m / 2) ** 2)
            surface_z = (dot - np.sqrt(np.maximum(discriminant, 0))) / ray_norm2
            patch = relative_depth[top:bottom, left:right]
            mask = (discriminant > 0) & (surface_z > 0) & np.isfinite(patch)
            if mask.sum() < 9:
                row["reason"] = "insufficient_valid_depth_samples"
                continue
            q = float(np.median(patch[mask]))
            inv_z = float(np.median(1 / surface_z[mask]))
            row.update(
                status="estimated",
                center_xyz_m=center.tolist(),
                center_range_m=float(np.linalg.norm(center)),
                center_z_m=float(center[2]),
                surface_patch_z_m=1 / inv_z,
                relative_inverse_depth=q,
                silhouette_disagreement=float(disagreement),
                camera_source=camera.source,
            )
            anchors.append({"detection_index": index, "relative_inverse_depth": q,
                            "surface_inverse_z_m": inv_z, "confidence": confidence})
        fit = fit_inverse_depth(anchors) if camera else {"status": "missing_camera_intrinsics"}
        if fit["status"] == "estimated":
            inliers = set(fit["inlier_detection_indices"])
            for row in rows:
                row["used_for_depth_fit"] = row["detection_index"] in inliers
                if row["status"] == "estimated":
                    inverse_z = fit["scale"] * row["relative_inverse_depth"] + fit["shift"]
                    low, high = fit["relative_inverse_depth_interval"]
                    row["fused_surface_z_m"] = (1 / inverse_z if inverse_z > 0
                                                and low <= row["relative_inverse_depth"] <= high else None)
        return {"diameter_m": self.diameter_m, "camera": asdict(camera) if camera else None,
                "detections": rows, "depth_fit": fit}

    @staticmethod
    def metric_depth(relative_depth, fit):
        """Return camera-axis surface Z in meters; NaN outside supported range."""
        if fit["status"] != "estimated":
            return None
        low, high = fit["relative_inverse_depth_interval"]
        inverse_z = fit["scale"] * np.asarray(relative_depth, dtype=np.float32) + fit["shift"]
        valid = np.isfinite(inverse_z) & (inverse_z > 0) & (relative_depth >= low) & (relative_depth <= high)
        metric = np.full(relative_depth.shape, np.nan, dtype=np.float32)
        np.divide(1, inverse_z, out=metric, where=valid)
        return metric
