# 002 — Run DINOv2 and Segment Anything on one image

Use a desktop Python 3.11 environment. Run commands from the project root, the directory containing the README. On macOS or Linux, create and activate the environment with the commands below.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows, use `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell. Install a matching PyTorch and torchvision build for your desktop. The baseline installation and remaining dependencies are below.

```sh
python -m pip install torch torchvision
python -m pip install transformers==4.55.4 pillow opencv-python numpy
python -m pip check
python -m pip freeze > requirements.txt
python -c "from pathlib import Path; [Path(d).mkdir(parents=True, exist_ok=True) for d in ('data/images', 'data/videos', 'data/reference', 'outputs')]"
```

1. Place a real image at `data/images/sample.jpg`. Note the pixel coordinates of a point inside the object, measured from the upper-left corner.
2. Run `python -m gpd.vision.test_dino`. For the selected small checkpoint and 224 × 224 input, expect a tensor of shape `(1, 257, 384)`. The first token represents the whole image. The remaining 256 correspond to the 16 × 16 patch grid.
3. Run `python -m gpd.vision.test_sam` and enter the point coordinates. Open `outputs/sam_mask.png` and `outputs/sam_overlay.jpg`. Check that the binary mask has the original dimensions and that the overlay covers the intended object.

[models.py](../../gpd/vision/models.py) loads each checkpoint on first use and reuses it within the process. The first run needs access to the Hugging Face weights or a populated local cache. Record the device and keep both output images with the input.

[Source log 002](../../logs/002%20%E2%80%94%20Downloading%20and%20Experimenting%20with%20DINO%20and%20%2042c2967ea97a8143a5bce5c895ba8299.md)
