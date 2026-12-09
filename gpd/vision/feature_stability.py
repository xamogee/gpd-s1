from PIL import Image, ImageEnhance
import torch.nn.functional as F
from gpd.vision.models import extract_features


def embedding(im):
    patches = extract_features(im)[0, 1:, :]
    return F.normalize(patches.mean(dim=0), dim=0)


def main():
    image = Image.open("data/reference/game_piece.jpg").convert("RGB")
    variants = {
        "original": image,
        "darkened": ImageEnhance.Brightness(image).enhance(0.65),
        "brightened": ImageEnhance.Brightness(image).enhance(1.25),
        "low_contrast": ImageEnhance.Contrast(image).enhance(0.65),
        "flipped": image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
    }

    reference = embedding(image)
    for name, im in variants.items():
        score = (reference @ embedding(im)).item()
        print(name, round(score, 5))


if __name__ == "__main__":
    main()
