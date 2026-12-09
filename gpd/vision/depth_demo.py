from pathlib import Path
import numpy as np
from PIL import Image
from transformers import pipeline


def main():
    Path("outputs").mkdir(exist_ok=True)
    image = Image.open("data/images/field.jpg").convert("RGB")
    estimator = pipeline(
        "depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf"
    )
    output = estimator(image)
    raw = output["predicted_depth"].detach().cpu().numpy().squeeze()
    np.save("outputs/relative_depth.npy", raw)
    output["depth"].save("outputs/relative_depth.png")
    print(raw.shape, float(raw.min()), float(raw.max()))


if __name__ == "__main__":
    main()
