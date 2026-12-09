def main():
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from gpd.vision.models import segment

    image = Image.open("data/images/sample.jpg").convert("RGB")

    print("Image dimensions:", image.size)

    x = int(input("Object center x: "))
    y = int(input("Object center y: "))

    mask = segment(image, (x, y))

    original = np.array(image)
    overlay = original.copy()

    overlay[mask] = [0, 255, 0]

    result = (0.65 * original + 0.35 * overlay).astype(np.uint8)

    Path("outputs").mkdir(exist_ok=True)
    Image.fromarray(result).save("outputs/sam_overlay.jpg")

    Image.fromarray(mask.astype(np.uint8) * 255).save("outputs/sam_mask.png")


if __name__ == "__main__":
    main()
