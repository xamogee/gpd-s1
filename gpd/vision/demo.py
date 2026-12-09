import argparse
from pathlib import Path
import cv2
import numpy as np
import torch.nn.functional as F

from PIL import Image
from gpd.vision.models import extract_features, segment

REFERENCE_PATH = "data/reference/game_piece.jpg"
TARGET_PATH = "data/images/field.jpg"

GRID_SIZE = 16


def main():
    parser = argparse.ArgumentParser(
        description="Locate a candidate patch and prompt SAM."
    )
    parser.add_argument(
        "--min-similarity", type=float, help="Threshold calibrated on separate images"
    )
    args = parser.parse_args()
    reference = Image.open(REFERENCE_PATH).convert("RGB")
    target = Image.open(TARGET_PATH).convert("RGB")

    # Extract reference game piece features.
    reference_features = extract_features(reference)
    reference_patches = reference_features[0, 1:, :]

    reference_vector = reference_patches.mean(dim=0)

    reference_vector = F.normalize(reference_vector, dim=0)

    # Extract target image features.
    target_features = extract_features(target)
    target_patches = target_features[0, 1:, :]

    target_patches = F.normalize(target_patches, dim=-1)

    # Calculate cosine similarity for every patch.
    similarities = target_patches @ reference_vector

    heatmap = similarities.reshape(GRID_SIZE, GRID_SIZE).cpu().numpy()

    # Identify the highest-scoring image patch.
    row, col = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    width, height = target.size

    # Convert patch coordinates to original image coordinates.
    x = int((col + 0.5) * width / GRID_SIZE)
    y = int((row + 0.5) * height / GRID_SIZE)

    score = float(heatmap[row, col])

    print("Candidate center:", (x, y))
    print("Cosine similarity:", score)

    # Use the candidate location as a SAM prompt.
    accepted = args.min_similarity is None or score >= args.min_similarity
    if accepted:
        mask = segment(target, (x, y))
    else:
        print("No valid game piece candidate")
        mask = np.zeros((height, width), dtype=bool)

    # Generate an annotated image.
    image = np.array(target)

    overlay = image.copy()
    overlay[mask] = [0, 255, 0]

    annotated = (0.65 * image + 0.35 * overlay).astype(np.uint8)

    # Convert the mask to a bounding box.
    ys, xs = np.where(mask)

    if len(xs) > 0:
        x1 = int(xs.min())
        y1 = int(ys.min())
        x2 = int(xs.max())
        y2 = int(ys.max())

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        print("Candidate bounding box:", [x1, y1, x2, y2])

    if accepted:
        cv2.circle(annotated, (x, y), 6, (255, 0, 0), -1)

    Path("outputs").mkdir(exist_ok=True)
    Image.fromarray(annotated).save("outputs/demo_detection.jpg")

    Image.fromarray(mask.astype(np.uint8) * 255).save("outputs/demo_mask.png")

    # Save a visualization of the similarity scores.
    normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    resized = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_LINEAR)

    colored = cv2.applyColorMap(resized, cv2.COLORMAP_JET)

    cv2.imwrite("outputs/similarity_heatmap.jpg", colored)


if __name__ == "__main__":
    main()
