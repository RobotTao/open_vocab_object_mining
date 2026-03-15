"""Shared utility functions for SigLIP encoding."""

from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers.models.siglip2 import Siglip2Tokenizer

SIGLIP_PROMPT_TEMPLATE = "This is a photo of {}."


def load_siglip_model(model_name: str = "google/siglip2-giant-opt-patch16-256"):
    """Load SigLIP model and processor."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers.models.siglip import (
        SiglipImageProcessor,
        SiglipModel,
        SiglipTokenizer,
    )

    if "siglip2" in model_name:
        from transformers.models.siglip2 import Siglip2Tokenizer

        processor = SiglipImageProcessor.from_pretrained(model_name)
        model = SiglipModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        model.eval()
        tokenizer = Siglip2Tokenizer.from_pretrained(model_name)
    elif "siglip" in model_name:

        processor = SiglipImageProcessor.from_pretrained(model_name)
        model = SiglipModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        model.eval()
        tokenizer = SiglipTokenizer.from_pretrained(model_name)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    return device, tokenizer, processor, model


def encode_image(image: Image.Image, device, processor, model) -> np.ndarray:
    """Encode a single image using SigLIP."""
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        image_embeds = model.get_image_features(**inputs)
        image_feature = (
            image_embeds.pooler_output
            if hasattr(image_embeds, "pooler_output")
            else image_embeds
        )
        image_features = image_feature.float().cpu().numpy()
        image_features = image_features / (
            np.linalg.norm(image_features, axis=-1, keepdims=True) + 1e-8
        )

    return image_features.astype(np.float32)


def encode_images_batch(
    images: List[Image.Image], device, processor, model
) -> List[np.ndarray]:
    """Encode a batch of images efficiently."""
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        image_embeds = model.get_image_features(**inputs)
        image_feature = (
            image_embeds.pooler_output
            if hasattr(image_embeds, "pooler_output")
            else image_embeds
        )
        image_features = image_feature.float().cpu().numpy()
        image_features = image_features / (
            np.linalg.norm(image_features, axis=-1, keepdims=True) + 1e-8
        )
    return image_features.astype(np.float32)


def encode_siglip_text(text: str, device, tokenizer, model) -> np.ndarray:
    """Encode text using SigLIP."""
    if isinstance(tokenizer, Siglip2Tokenizer):
        inputs = tokenizer(
            text=text,
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        ).to(device)
    else:
        inputs = tokenizer(text=text, return_tensors="pt", padding="max_length").to(
            device
        )
    with torch.no_grad():
        text_embeds = model.get_text_features(**inputs)
        text_feature = (
            text_embeds.pooler_output
            if hasattr(text_embeds, "pooler_output")
            else text_embeds
        )
        text_features = text_feature.float().cpu().numpy()
        text_features = text_features / (
            np.linalg.norm(text_features, axis=-1, keepdims=True) + 1e-8
        )
    return text_features.astype(np.float32)


def construct_siglip_query(text_query: str) -> str:
    """Construct a SigLIP query from the user input."""
    return SIGLIP_PROMPT_TEMPLATE.format(text_query.strip().lower())


def construct_grounding_dino_text_prompt(text_query: str) -> str:
    """Construct a grounding text prompt from the user input."""
    text = text_query.strip().lower()
    if not text.startswith("a "):
        text = "a " + text
    return text


def draw_boxes_on_image(
    image: Image.Image, boxes: List[List[float]], labels: List[str], scores: List[float]
) -> Image.Image:
    # Draw bounding boxes with labels and scores on the image
    img = image.copy()
    draw = ImageDraw.Draw(img)
    try:
        # Example using 'arial.ttf', adjust path as needed for your OS
        font_path = "arial.ttf"
        font_size = 16  # Set a large font size
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        st.warning("Custom font not found. Using default font.")
        font = ImageFont.load_default()
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
        text = f"{label}: {score:.2f}"
        draw.text(((x1 + x2) / 2, y1 - font_size - 2), text, fill="red", font=font)
    return img
