"""DINOv2 semantic segmentation based on facebookresearch/dinov2.

Follows the official notebook architecture:
https://github.com/facebookresearch/dinov2/blob/main/notebooks/semantic_segmentation.ipynb

Supports:
1. Pure-PyTorch inference with Meta's official pretrained linear/ms BNHead
   checkpoints (ADE20K 150 classes or VOC2012 21 classes) on top of
   HuggingFace Dinov2Model (no mmseg dependency required).
2. Optional mmseg compatibility via ``create_segmenter`` when mmseg is installed.
3. Fitting a frozen-backbone DINOv2 BNHead directly on the project's YOLO
   game-piece dataset (circular masks from boxes) for FRC semantic segmentation.
"""

from __future__ import annotations

import argparse
from functools import partial
import itertools
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"

BACKBONE_ARCHS = {
    "small": "vits14",
    "base": "vitb14",
    "large": "vitl14",
    "giant": "vitg14",
}

HF_BACKBONES = {
    "small": "facebook/dinov2-small",
    "base": "facebook/dinov2-base",
    "large": "facebook/dinov2-large",
    "giant": "facebook/dinov2-giant",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VOC2012_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

GAME_PIECE_CLASSES = ["background", "game_piece"]


def _pascal_colormap(num_classes: int) -> np.ndarray:
    """Standard deterministic Pascal VOC / ADE20K-style RGB palette."""
    cmap = np.zeros((num_classes, 3), dtype=np.uint8)
    for idx in range(num_classes):
        r = g = b = 0
        c = idx
        for bit in range(8):
            r |= ((c >> 0) & 1) << (7 - bit)
            g |= ((c >> 1) & 1) << (7 - bit)
            b |= ((c >> 2) & 1) << (7 - bit)
            c >>= 3
        cmap[idx] = [r, g, b]
    return cmap


DATASET_COLORMAPS = {
    "ade20k": _pascal_colormap(151),
    "voc2012": _pascal_colormap(21),
    "game_piece": np.array([[0, 0, 0], [255, 200, 0]], dtype=np.uint8),
}


def head_urls(
    backbone_size: str = "small",
    head_dataset: str = "ade20k",
    head_type: str = "linear",
) -> tuple[str, str]:
    """Return official Meta DINOv2 (config_url, checkpoint_url) for a segmentation head."""
    if backbone_size not in BACKBONE_ARCHS:
        raise ValueError(f"Unknown backbone_size {backbone_size!r}; choose from {sorted(BACKBONE_ARCHS)}")
    if head_dataset not in ("ade20k", "voc2012"):
        raise ValueError(f"Unknown head_dataset {head_dataset!r}; choose 'ade20k' or 'voc2012'")
    if head_type not in ("linear", "ms"):
        raise ValueError(f"Unknown head_type {head_type!r}; choose 'linear' or 'ms'")
    backbone_name = f"dinov2_{BACKBONE_ARCHS[backbone_size]}"
    base = f"{DINOV2_BASE_URL}/{backbone_name}/{backbone_name}_{head_dataset}_{head_type}"
    return f"{base}_config.py", f"{base}_head.pth"


def load_config_from_url(url: str) -> str:
    """Download a text config from Meta's DINOv2 public bucket (matching the notebook)."""
    with urllib.request.urlopen(url) as response:
        return response.read().decode()


def download_head_checkpoint(
    backbone_size: str = "small",
    head_dataset: str = "ade20k",
    head_type: str = "linear",
    cache_dir: str | Path = "outputs/dinov2_weights",
) -> Path:
    """Download (if missing) and return the local path to Meta's official head checkpoint."""
    _, ckpt_url = head_urls(backbone_size, head_dataset, head_type)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / Path(ckpt_url).name
    if not target.exists():
        urllib.request.urlretrieve(ckpt_url, target)
    return target


class CenterPadding(nn.Module):
    """Pad spatial tensor dimensions symmetrically to a multiple of patch_size (14)."""

    def __init__(self, multiple: int = 14):
        super().__init__()
        self.multiple = multiple

    def _get_pad(self, size: int) -> tuple[int, int]:
        new_size = math.ceil(size / self.multiple) * self.multiple
        pad_size = new_size - size
        pad_size_left = pad_size // 2
        pad_size_right = pad_size - pad_size_left
        return pad_size_left, pad_size_right

    def pad_amounts(self, height: int, width: int) -> tuple[int, int, int, int]:
        pad_left, pad_right = self._get_pad(width)
        pad_top, pad_bottom = self._get_pad(height)
        return pad_left, pad_right, pad_top, pad_bottom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pads = list(itertools.chain.from_iterable(self._get_pad(m) for m in x.shape[:1:-1]))
        return F.pad(x, pads)


def create_segmenter(cfg, backbone_model):
    """Official notebook mmseg helper (requires mmseg when invoked)."""
    from mmseg.apis import init_segmentor  # type: ignore

    model = init_segmentor(cfg)
    model.backbone.forward = partial(
        backbone_model.get_intermediate_layers,
        n=cfg.model.backbone.out_indices,
        reshape=True,
    )
    if hasattr(backbone_model, "patch_size"):
        model.backbone.register_forward_pre_hook(
            lambda _, x: CenterPadding(backbone_model.patch_size)(x[0])
        )
    model.init_weights()
    return model


class BNHead(nn.Module):
    """Pure-PyTorch equivalent of facebookresearch/dinov2 BNHead (BatchNorm2d + 1x1 Conv)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        resize_factors: list[float] | None = None,
        align_corners: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.resize_factors = resize_factors
        self.align_corners = align_corners
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv_seg = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def _transform_inputs(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        if len(inputs) == 1:
            x = inputs[0]
            if self.resize_factors is not None:
                x = F.interpolate(
                    x,
                    scale_factor=self.resize_factors[0],
                    mode="bilinear",
                    align_corners=self.align_corners,
                )
            return x
        target_size = inputs[0].shape[2:]
        resized = []
        for idx, feat in enumerate(inputs):
            if self.resize_factors is not None:
                feat = F.interpolate(
                    feat,
                    scale_factor=self.resize_factors[idx],
                    mode="bilinear",
                    align_corners=self.align_corners,
                )
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat,
                    size=target_size,
                    mode="bilinear",
                    align_corners=self.align_corners,
                )
            resized.append(feat)
        return torch.cat(resized, dim=1)

    def _forward_feature(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        x = self._transform_inputs(inputs)
        return self.bn(x)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        return self.conv_seg(self._forward_feature(inputs))


def _extract_head_state_dict(raw_ckpt: dict) -> dict[str, torch.Tensor]:
    state = raw_ckpt.get("state_dict", raw_ckpt)
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("decode_head."):
            cleaned[key[len("decode_head.") :]] = value
        elif key.startswith(("bn.", "conv_seg.")):
            cleaned[key] = value
    if "conv_seg.weight" not in cleaned or "bn.weight" not in cleaned:
        raise KeyError(
            f"Checkpoint does not contain expected BNHead keys (bn.*, conv_seg.*); "
            f"found {sorted(state.keys())[:10]}"
        )
    return cleaned


class Dinov2SemanticSegmenter(nn.Module):
    """Frozen DINOv2 ViT backbone + BNHead semantic segmentation model."""

    def __init__(
        self,
        backbone_size: str = "small",
        num_classes: int = 150,
        out_indices: list[int] | None = None,
        use_cls_token: bool = False,
        dataset: str = "ade20k",
        device: str | None = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        if backbone_size not in HF_BACKBONES:
            raise ValueError(f"Unknown backbone_size {backbone_size!r}")
        self.backbone_size = backbone_size
        self.hf_model_id = HF_BACKBONES[backbone_size]
        self.dataset = dataset
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.backbone = AutoModel.from_pretrained(
                self.hf_model_id, local_files_only=True
            )
        except OSError:
            if local_files_only:
                raise
            self.backbone = AutoModel.from_pretrained(self.hf_model_id, local_files_only=False)

        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self.patch_size = int(self.backbone.config.patch_size)
        self.embed_dim = int(self.backbone.config.hidden_size)
        self.num_layers = int(self.backbone.config.num_hidden_layers)
        self.use_cls_token = use_cls_token
        self.out_indices = (
            list(out_indices) if out_indices is not None else [self.num_layers - 1]
        )

        multiplier = 2 if use_cls_token else 1
        in_channels = self.embed_dim * len(self.out_indices) * multiplier
        self.padding = CenterPadding(self.patch_size)
        self.decode_head = BNHead(in_channels=in_channels, num_classes=num_classes)
        self.to(self.device_str)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        backbone_size: str = "small",
        dataset: str = "ade20k",
        device: str | None = None,
        local_files_only: bool = False,
    ) -> "Dinov2SemanticSegmenter":
        """Load a Meta DINOv2 linear/ms BNHead checkpoint or custom-trained BNHead."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        state = _extract_head_state_dict(ckpt)
        num_classes, in_channels = state["conv_seg.weight"].shape[:2]

        backbone_size = meta.get("backbone_size", backbone_size)
        dataset = meta.get("dataset", dataset)

        probe = cls(
            backbone_size=backbone_size,
            num_classes=num_classes,
            out_indices=[0],
            dataset=dataset,
            device=device,
            local_files_only=local_files_only,
        )
        embed_dim = probe.embed_dim
        num_layers = probe.num_layers

        if "out_indices" in meta:
            out_indices = [int(i) for i in meta["out_indices"]]
            use_cls = bool(meta.get("use_cls_token", False))
        elif in_channels == embed_dim:
            out_indices = [num_layers - 1]
            use_cls = False
        elif in_channels == 4 * embed_dim:
            out_indices = [num_layers - 4, num_layers - 3, num_layers - 2, num_layers - 1]
            use_cls = False
        elif in_channels == 2 * embed_dim:
            out_indices = [num_layers - 1]
            use_cls = True
        elif in_channels == 8 * embed_dim:
            out_indices = [num_layers - 4, num_layers - 3, num_layers - 2, num_layers - 1]
            use_cls = True
        else:
            raise ValueError(
                f"Cannot infer out_indices for in_channels={in_channels} with embed_dim={embed_dim}"
            )

        probe.out_indices = out_indices
        probe.use_cls_token = use_cls
        probe.decode_head = BNHead(in_channels=in_channels, num_classes=num_classes)
        probe.decode_head.load_state_dict(state, strict=True)
        probe.to(probe.device_str)
        probe.eval()
        return probe

    def save_head(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "backbone_size": self.backbone_size,
            "hf_model_id": self.hf_model_id,
            "dataset": self.dataset,
            "out_indices": self.out_indices,
            "use_cls_token": self.use_cls_token,
            "num_classes": self.decode_head.num_classes,
            "in_channels": self.decode_head.in_channels,
        }
        if extra_meta:
            meta.update(extra_meta)
        payload = {
            "meta": meta,
            "state_dict": {f"decode_head.{k}": v.cpu() for k, v in self.decode_head.state_dict().items()},
        }
        torch.save(payload, path)
        return path

    def extract_feature_maps(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        """Run CenterPadding + frozen DINOv2 and return reshaped intermediate feature maps."""
        padded = self.padding(pixel_values)
        b, _, h_pad, w_pad = padded.shape
        h_grid = h_pad // self.patch_size
        w_grid = w_pad // self.patch_size

        with torch.inference_mode():
            outputs = self.backbone(pixel_values=padded, output_hidden_states=True)
            hidden_states = outputs.hidden_states

        num_register_tokens = int(getattr(self.backbone.config, "num_register_tokens", 0))
        patch_offset = 1 + num_register_tokens

        feature_maps: list[torch.Tensor] = []
        for idx in self.out_indices:
            layer_idx = idx if idx >= 0 else self.num_layers + idx
            tokens = self.backbone.layernorm(hidden_states[layer_idx + 1])
            patch_tokens = tokens[:, patch_offset:, :]
            fmap = patch_tokens.reshape(b, h_grid, w_grid, self.embed_dim).permute(0, 3, 1, 2).contiguous()
            if self.use_cls_token:
                cls_token = tokens[:, 0, :].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h_grid, w_grid)
                fmap = torch.cat([fmap, cls_token], dim=1)
            feature_maps.append(fmap.detach())
        return feature_maps

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Predict dense pixel logits matching the input (H, W) after removing CenterPadding."""
        _, _, orig_h, orig_w = pixel_values.shape
        pad_left, pad_right, pad_top, pad_bottom = self.padding.pad_amounts(orig_h, orig_w)
        padded_h = orig_h + pad_top + pad_bottom
        padded_w = orig_w + pad_left + pad_right

        fmaps = self.extract_feature_maps(pixel_values)
        logits = self.decode_head(fmaps)
        upsampled = F.interpolate(
            logits, size=(padded_h, padded_w), mode="bilinear", align_corners=False
        )
        return upsampled[:, :, pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]

    @staticmethod
    def preprocess_image(image: Image.Image, short_side: int = 518) -> torch.Tensor:
        """Resize keeping aspect ratio and normalize with ImageNet stats."""
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        w, h = rgb.size
        if short_side is not None and short_side > 0:
            scale = short_side / min(w, h)
            new_w = max(14, int(round(w * scale)))
            new_h = max(14, int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        short_side: int = 518,
        scale_count: int = 1,
        flip_tta: bool = False,
        max_logit_side: int = 1024,
    ) -> dict:
        """Run single- or multi-scale semantic segmentation matching the DINOv2 notebook."""
        self.eval()
        upright = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = upright.size

        # Cap logit accumulation resolution to prevent OOM on high-MP images (e.g. 150-class 24MP).
        logit_scale = min(1.0, max_logit_side / max(orig_w, orig_h)) if max_logit_side else 1.0
        work_w = max(1, int(round(orig_w * logit_scale)))
        work_h = max(1, int(round(orig_h * logit_scale)))

        all_scales = [1.0, 0.75, 1.25, 0.5, 1.5]
        scales = all_scales[: max(1, min(scale_count, len(all_scales)))]

        accum_logits: torch.Tensor | None = None
        views = 0
        for scale in scales:
            scaled_short = max(28, int(round(short_side * scale)))
            inp = self.preprocess_image(upright, short_side=scaled_short).to(self.device_str)
            logits = self.forward(inp)
            logits = F.interpolate(
                logits, size=(work_h, work_w), mode="bilinear", align_corners=False
            )
            accum_logits = logits if accum_logits is None else accum_logits + logits
            views += 1

            if flip_tta:
                flipped = torch.flip(inp, dims=[3])
                flip_logits = torch.flip(self.forward(flipped), dims=[3])
                flip_logits = F.interpolate(
                    flip_logits, size=(work_h, work_w), mode="bilinear", align_corners=False
                )
                accum_logits = accum_logits + flip_logits
                views += 1

        assert accum_logits is not None
        mean_logits = accum_logits / float(views)
        probs = torch.softmax(mean_logits, dim=1)[0]
        class_work = mean_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        conf_work = probs.max(dim=0).values.cpu().numpy().astype(np.float32)

        if (work_w, work_h) != (orig_w, orig_h):
            class_map = np.asarray(
                Image.fromarray(class_work, mode="L").resize((orig_w, orig_h), Image.NEAREST),
                dtype=np.uint8,
            )
            confidence_map = np.asarray(
                Image.fromarray(conf_work, mode="F").resize((orig_w, orig_h), Image.BILINEAR),
                dtype=np.float32,
            )
        else:
            class_map = class_work
            confidence_map = conf_work

        return {
            "class_map": class_map,
            "confidence_map": confidence_map,
            "num_classes": int(mean_logits.shape[1]),
            "image_size": (orig_w, orig_h),
        }


def render_segmentation(
    segmentation_map: np.ndarray,
    dataset: str = "ade20k",
    image: Image.Image | None = None,
    alpha: float = 0.55,
) -> Image.Image:
    """Render a 2D class-index map using the dataset colormap (and optional image overlay)."""
    cmap = DATASET_COLORMAPS.get(dataset, _pascal_colormap(int(segmentation_map.max()) + 1))
    # Official ADE20K heads predict 0..149; shift by +1 when using 151-entry palette with bg=0.
    offset = 1 if dataset == "ade20k" and cmap.shape[0] == 151 else 0
    indices = np.clip(segmentation_map.astype(np.int64) + offset, 0, cmap.shape[0] - 1)
    color_mask = cmap[indices]
    if image is None:
        return Image.fromarray(color_mask, mode="RGB")
    base = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32)
    if base.shape[:2] != color_mask.shape[:2]:
        color_mask = np.asarray(
            Image.fromarray(color_mask).resize((base.shape[1], base.shape[0]), Image.NEAREST)
        )
    if dataset == "game_piece":
        fg = segmentation_map > 0
        blended = base.copy()
        blended[fg] = (1.0 - alpha) * base[fg] + alpha * color_mask[fg].astype(np.float32)
    else:
        blended = (1.0 - alpha) * base + alpha * color_mask.astype(np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def _yolo_boxes_to_sphere_mask(label_path: Path, height: int, width: int) -> np.ndarray:
    """Rasterize YOLO axis-aligned boxes of spherical game pieces into a binary mask."""
    mask = np.zeros((height, width), dtype=np.int64)
    if not label_path.exists():
        return mask
    yy, xx = np.ogrid[:height, :width]
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        cx_px, cy_px = cx * width, cy * height
        rx = max(1.0, bw * width / 2.0)
        ry = max(1.0, bh * height / 2.0)
        ellipse = ((xx - cx_px) / rx) ** 2 + ((yy - cy_px) / ry) ** 2 <= 1.0
        mask[ellipse] = 1
    return mask


def train_game_piece_head(
    dataset_root: str | Path = "dataset",
    output_checkpoint: str | Path = "runs/gpd/dinov2_game_piece_head.pth",
    backbone_size: str = "small",
    short_side: int = 336,
    epochs: int = 25,
    lr: float = 5e-2,
    use_multilayer: bool = True,
    device: str | None = None,
) -> dict:
    """Train a frozen-DINOv2 BNHead for FRC game-piece semantic segmentation."""
    dataset_root = Path(dataset_root)
    train_images = sorted((dataset_root / "train" / "images").glob("*.*"))
    val_images = sorted((dataset_root / "valid" / "images").glob("*.*"))
    if not train_images:
        raise FileNotFoundError(f"No training images found in {dataset_root / 'train' / 'images'}")

    out_indices = [8, 9, 10, 11] if use_multilayer else [11]
    model = Dinov2SemanticSegmenter(
        backbone_size=backbone_size,
        num_classes=2,
        out_indices=out_indices,
        dataset="game_piece",
        device=device,
        local_files_only=True,
    )

    def _extract_split(image_paths: list[Path], split_name: str):
        cached = []
        label_dir = dataset_root / split_name / "labels"
        for img_path in image_paths:
            with Image.open(img_path) as im:
                inp = model.preprocess_image(im, short_side=short_side).to(model.device_str)
            _, _, h, w = inp.shape
            pad_l, pad_r, pad_t, pad_b = model.padding.pad_amounts(h, w)
            fmaps = model.extract_feature_maps(inp)
            fmap_h, fmap_w = fmaps[0].shape[2:]
            mask_full = _yolo_boxes_to_sphere_mask(label_dir / f"{img_path.stem}.txt", h, w)
            mask_t = torch.from_numpy(mask_full).unsqueeze(0).unsqueeze(0).float()
            mask_padded = F.pad(mask_t, (pad_l, pad_r, pad_t, pad_b), value=0.0)
            mask_grid = F.interpolate(mask_padded, size=(fmap_h, fmap_w), mode="nearest")[0, 0].long()
            cached.append(([f.cpu() for f in fmaps], mask_grid))
        return cached

    t0 = time.perf_counter()
    train_cache = _extract_split(train_images, "train")
    val_cache = _extract_split(val_images, "valid")

    pos_pixels = sum(int((m == 1).sum()) for _, m in train_cache)
    neg_pixels = sum(int((m == 0).sum()) for _, m in train_cache)
    pos_weight = min(12.0, max(1.0, neg_pixels / max(1, pos_pixels)))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight], device=model.device_str)
    )
    optimizer = torch.optim.AdamW(model.decode_head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_iou = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.decode_head.train()
        total_loss = 0.0
        for fmaps_cpu, target_cpu in train_cache:
            fmaps = [f.to(model.device_str) for f in fmaps_cpu]
            target = target_cpu.unsqueeze(0).to(model.device_str)
            optimizer.zero_grad()
            logits = model.decode_head(fmaps)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        model.decode_head.eval()
        tp = fp = fn = 0
        with torch.inference_mode():
            for fmaps_cpu, target_cpu in val_cache:
                fmaps = [f.to(model.device_str) for f in fmaps_cpu]
                pred = model.decode_head(fmaps).argmax(dim=1)[0].cpu()
                tp += int(((pred == 1) & (target_cpu == 1)).sum())
                fp += int(((pred == 1) & (target_cpu == 0)).sum())
                fn += int(((pred == 0) & (target_cpu == 1)).sum())
        val_iou = tp / max(1, tp + fp + fn)
        val_precision = tp / max(1, tp + fp)
        val_recall = tp / max(1, tp + fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / len(train_cache), 4),
                "val_fg_iou": round(val_iou, 4),
                "val_precision": round(val_precision, 4),
                "val_recall": round(val_recall, 4),
            }
        )
        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {k: v.cpu().clone() for k, v in model.decode_head.state_dict().items()}

    if best_state is not None:
        model.decode_head.load_state_dict(best_state)
    elapsed = round(time.perf_counter() - t0, 2)
    saved = model.save_head(
        output_checkpoint,
        extra_meta={
            "train_images": len(train_images),
            "val_images": len(val_images),
            "short_side": short_side,
            "best_val_fg_iou": round(best_iou, 4),
            "pos_class_weight": round(pos_weight, 3),
            "elapsed_seconds": elapsed,
        },
    )
    return {
        "checkpoint": str(saved),
        "backbone": model.hf_model_id,
        "out_indices": model.out_indices,
        "train_images": len(train_images),
        "val_images": len(val_images),
        "best_val_fg_iou": round(best_iou, 4),
        "final_metrics": history[-1],
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="DINOv2 semantic segmentation (facebookresearch/dinov2 BNHead)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train-game-piece", help="Train a frozen-DINOv2 BNHead on dataset/.")
    p_train.add_argument("--dataset", default="dataset")
    p_train.add_argument("--output", default="runs/gpd/dinov2_game_piece_head.pth")
    p_train.add_argument("--backbone-size", default="small", choices=sorted(BACKBONE_ARCHS))
    p_train.add_argument("--short-side", type=int, default=336)
    p_train.add_argument("--epochs", type=int, default=25)
    p_train.add_argument("--lr", type=float, default=5e-2)
    p_train.add_argument("--single-layer", action="store_true")
    p_train.add_argument("--device", default=None)

    p_pred = sub.add_parser("predict", help="Run semantic segmentation on an image or directory.")
    p_pred.add_argument("--source", required=True, help="Image file or directory")
    p_pred.add_argument("--output", required=True, help="Output directory")
    p_pred.add_argument("--head-checkpoint", default=None, help="Path to local BNHead .pth file")
    p_pred.add_argument("--backbone-size", default="small", choices=sorted(BACKBONE_ARCHS))
    p_pred.add_argument("--head-dataset", default="ade20k", choices=["ade20k", "voc2012", "game_piece"])
    p_pred.add_argument("--head-type", default="linear", choices=["linear", "ms"])
    p_pred.add_argument("--short-side", type=int, default=518)
    p_pred.add_argument("--scale-count", type=int, default=1)
    p_pred.add_argument("--flip-tta", action="store_true")
    p_pred.add_argument("--no-npy", action="store_true")
    p_pred.add_argument("--max-vis-side", type=int, default=None)
    p_pred.add_argument("--limit", type=int, default=None)
    p_pred.add_argument("--device", default=None)

    args = parser.parse_args()
    if args.command == "train-game-piece":
        result = train_game_piece_head(
            dataset_root=args.dataset,
            output_checkpoint=args.output,
            backbone_size=args.backbone_size,
            short_side=args.short_side,
            epochs=args.epochs,
            lr=args.lr,
            use_multilayer=not args.single_layer,
            device=args.device,
        )
        print(json.dumps(result, indent=2))
        return

    ckpt_path = args.head_checkpoint
    if ckpt_path is None:
        if args.head_dataset == "game_piece":
            ckpt_path = "runs/gpd/dinov2_game_piece_head.pth"
        else:
            ckpt_path = str(
                download_head_checkpoint(
                    backbone_size=args.backbone_size,
                    head_dataset=args.head_dataset,
                    head_type=args.head_type,
                )
            )

    segmenter = Dinov2SemanticSegmenter.from_checkpoint(
        ckpt_path,
        backbone_size=args.backbone_size,
        dataset=args.head_dataset,
        device=args.device,
    )

    source = Path(args.source)
    if source.is_dir():
        images = sorted(
            p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    else:
        images = [source]
    if args.limit is not None:
        images = images[: args.limit]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_path in images:
        t0 = time.perf_counter()
        with Image.open(img_path) as im:
            pred = segmenter.predict(
                im,
                short_side=args.short_side,
                scale_count=args.scale_count,
                flip_tta=args.flip_tta,
            )
            vis_im = ImageOps.exif_transpose(im).convert("RGB")
            vis_map = pred["class_map"]
            if args.max_vis_side is not None and max(vis_im.size) > args.max_vis_side:
                scale = args.max_vis_side / max(vis_im.size)
                vis_size = (
                    max(1, int(round(vis_im.width * scale))),
                    max(1, int(round(vis_im.height * scale))),
                )
                vis_im = vis_im.resize(vis_size, Image.BILINEAR)
                vis_map = np.asarray(
                    Image.fromarray(vis_map, mode="L").resize(vis_size, Image.NEAREST),
                    dtype=np.uint8,
                )
            overlay = render_segmentation(vis_map, dataset=segmenter.dataset, image=vis_im)
            color_only = render_segmentation(vis_map, dataset=segmenter.dataset)
        elapsed = round(time.perf_counter() - t0, 3)

        stem = img_path.stem
        if not args.no_npy:
            np.save(out_dir / f"{stem}_seg.npy", pred["class_map"])
        overlay.save(out_dir / f"{stem}_overlay.jpg", quality=90)
        color_only.save(out_dir / f"{stem}_mask.png")

        unique, counts = np.unique(pred["class_map"], return_counts=True)
        total_px = int(pred["class_map"].size)
        class_ratios = {
            str(int(c)): round(float(n) / total_px, 4) for c, n in zip(unique, counts)
        }
        rows.append(
            {
                "image": str(img_path),
                "image_size": list(pred["image_size"]),
                "class_pixel_ratios": class_ratios,
                "seconds": elapsed,
            }
        )

    summary = {
        "source": str(source),
        "backbone": segmenter.hf_model_id,
        "head_checkpoint": str(ckpt_path),
        "dataset": segmenter.dataset,
        "out_indices": segmenter.out_indices,
        "num_classes": segmenter.decode_head.num_classes,
        "images_processed": len(rows),
        "images": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=2))


if __name__ == "__main__":
    main()

