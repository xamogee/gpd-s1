from functools import lru_cache

import torch
from transformers import AutoImageProcessor, AutoModel, SamProcessor, SamModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINO_ID = "facebook/dinov2-small"
SAM_ID = "facebook/sam-vit-base"


@lru_cache(maxsize=1)
def load_dino():
    processor = AutoImageProcessor.from_pretrained(DINO_ID)
    model = AutoModel.from_pretrained(DINO_ID).to(DEVICE).eval()
    return processor, model


@lru_cache(maxsize=1)
def load_sam():
    processor = SamProcessor.from_pretrained(SAM_ID)
    model = SamModel.from_pretrained(SAM_ID).to(DEVICE).eval()
    return processor, model


@torch.inference_mode()
def extract_features(image):
    dino_processor, dino_model = load_dino()
    image = image.convert("RGB").resize((224, 224))

    inputs = dino_processor(
        images=image, return_tensors="pt", do_resize=False, do_center_crop=False
    ).to(DEVICE)

    outputs = dino_model(**inputs)

    return outputs.last_hidden_state


@torch.inference_mode()
def segment(image, point):
    if not (0 <= point[0] < image.width and 0 <= point[1] < image.height):
        raise ValueError(f"Point {point} is outside the {image.size} image")
    sam_processor, sam_model = load_sam()
    inputs = sam_processor(
        images=image.convert("RGB"),
        input_points=[[[float(point[0]), float(point[1])]]],
        input_labels=[[1]],
        return_tensors="pt",
    ).to(DEVICE)

    outputs = sam_model(**inputs)

    masks = sam_processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )

    best = outputs.iou_scores[0, 0].argmax().item()
    mask = masks[0][0, best].numpy()

    return mask
