import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from utils import (
    construct_grounding_dino_text_prompt,
    construct_siglip_query,
    draw_boxes_on_image,
    encode_image,
    encode_siglip_text,
    load_siglip_model,
)

###############################
# Configuration
###############################
GROUNDING_DINO_MODEL_NAME = "IDEA-Research/grounding-dino-base"

DEFAULT_INDEX_DIR = "./index_data"


def get_index_paths() -> Tuple[str, str, str]:
    """
    Resolve the current index directory and related file paths.
    Allows the user to change the index folder at runtime.
    """
    index_dir = st.session_state.get("index_dir", DEFAULT_INDEX_DIR)
    embeddings_file = os.path.join(index_dir, "embeddings.npy")
    metadata_file = os.path.join(index_dir, "metadata.jsonl")
    faiss_index_file = os.path.join(index_dir, "index.faiss")
    return (
        embeddings_file,
        metadata_file,
        faiss_index_file,
    )


###############################
# Data structures
###############################


@dataclass
class RegionMetadata:
    image_path: str
    region_type: str  # "global", "2x2", "3x3"
    row: int
    col: int


###############################
# Model loading
###############################


@st.cache_resource(show_spinner=True)
def load_siglip_device_and_model():
    return load_siglip_model()


###############################
# Image utilities
###############################


###############################
# Index loading & search
###############################


@st.cache_resource(show_spinner=True)
def load_index() -> Tuple[Optional[faiss.IndexFlatIP], List[RegionMetadata]]:
    (
        embeddings_file,
        metadata_file,
        faiss_index_file,
    ) = get_index_paths()

    if not os.path.exists(metadata_file):
        return None, []

    # Prefer loading FAISS-native index if available; otherwise fall back to embeddings.
    if os.path.exists(faiss_index_file):
        index: faiss.IndexFlatIP = faiss.read_index(faiss_index_file)
    else:
        if not os.path.exists(embeddings_file):
            return None, []
        embeddings = np.load(embeddings_file).astype("float32")
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

    metadata: List[RegionMetadata] = []
    with open(metadata_file, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            metadata.append(
                RegionMetadata(
                    image_path=obj["image_path"],
                    region_type=obj["region_type"],
                    row=obj["row"],
                    col=obj["col"],
                )
            )

    return index, metadata


def search_index(
    query_emb: np.ndarray,
    index: faiss.IndexFlatIP,
    metadata: List[RegionMetadata],
    top_k: int,
    score_threshold: float,
) -> List[Tuple[RegionMetadata, float]]:
    if index is None or len(metadata) == 0:
        return []

    # Find max occurrences per image
    image_counts: Dict[str, int] = {}
    for meta in metadata:
        image_counts[meta.image_path] = image_counts.get(meta.image_path, 0) + 1
    max_occurrences = max(image_counts.values()) if image_counts else 1

    # Search for more results to account for multiple embeddings per image
    search_k = top_k * max_occurrences
    scores, idxs = index.search(query_emb, search_k)
    scores = scores[0]
    idxs = idxs[0]

    # Group by image_path and keep highest score per image
    best_per_image: Dict[str, Tuple[RegionMetadata, float]] = {}
    for score, idx in zip(scores, idxs):
        if idx < 0:
            continue
        if score < score_threshold:
            continue
        meta = metadata[idx]
        if (
            meta.image_path not in best_per_image
            or score > best_per_image[meta.image_path][1]
        ):
            best_per_image[meta.image_path] = (meta, float(score))

    # Sort by score and return top K
    sorted_results = sorted(best_per_image.values(), key=lambda x: x[1], reverse=True)
    return sorted_results[:top_k]


###############################
# Grounding DINO integration
###############################

from transformers.models.grounding_dino import (
    GroundingDinoForObjectDetection,
    GroundingDinoProcessor,
)


@st.cache_resource(show_spinner=True)
def load_grounding_dino():
    try:
        processor = GroundingDinoProcessor.from_pretrained(GROUNDING_DINO_MODEL_NAME)
        model = GroundingDinoForObjectDetection.from_pretrained(
            GROUNDING_DINO_MODEL_NAME
        )
        if torch.cuda.is_available():
            model = model.to("cuda")
        return processor, model
    except Exception as e:
        st.error(f"Failed to load Grounding DINO: {e}")
        return None


def run_grounding_dino_on_image(
    image_path: str,
    text_prompt: str,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
) -> Optional[Image.Image]:
    """Run Grounding DINO and return annotated image."""
    gd_result = get_grounding_dino_results(
        image_path, text_prompt, box_threshold, text_threshold
    )
    if gd_result is None:
        return None
    image, boxes, labels, scores = gd_result
    return draw_boxes_on_image(image, boxes, labels, scores)


@dataclass
class GroundingDinoResult:
    boxes: List[List[float]]
    scores: List[float]
    labels: List[str]


def get_grounding_dino_results(
    image_path: str,
    text_prompt: str,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
) -> Optional[Tuple[Image.Image, List[List[float]], List[str], List[float]]]:
    """Run Grounding DINO and return image with detection results."""
    gd = load_grounding_dino()
    if gd is None:
        return None

    processor, model = gd

    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=[[text_prompt]], images=image, return_tensors="pt").to(
            model.device
        )

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)],
        )
        result = results[0]
        if result is None or len(result["boxes"]) == 0:
            return None

        boxes = result["boxes"].cpu().numpy().tolist()
        labels = result["labels"]
        scores = result["scores"].cpu().numpy().tolist()
        return image, boxes, labels, scores
    except Exception:
        return None


###############################
# Streamlit UI
###############################


def main():
    st.set_page_config(
        page_title="Open Vocabulary Object Mining",
        layout="wide",
    )

    st.title("Open Vocabulary Object Mining Tool")
    st.markdown(
        "Index a folder of images with SigLIP, search by text or image, "
        "and localize objects with Grounding DINO."
    )

    # Ensure default index directory is set in session state.
    if "index_dir" not in st.session_state:
        st.session_state["index_dir"] = DEFAULT_INDEX_DIR

    # Sidebar controls for selecting the index data folder and sliders.
    with st.sidebar:
        st.markdown("**Configuration**")
        top_k = st.slider("Max number of results", 1, 50, 10)
        score_threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.1, 0.01)

        st.markdown("---")
        st.markdown("**Grounding DINO Settings**")
        box_threshold = st.slider("Box threshold", 0.0, 0.9, 0.25, 0.01)
        text_threshold = st.slider("Text threshold", 0.0, 0.9, 0.25, 0.01)

    # Index folder input
    new_index_dir = st.text_input(
        "Index folder",
        value=st.session_state["index_dir"],
        help="Path to the index folder",
    )
    if new_index_dir and os.path.isdir(new_index_dir):
        st.session_state["index_dir"] = os.path.abspath(new_index_dir)

    st.subheader("Search index and run Grounding DINO")

    index, metadata = load_index()
    if index is None or len(metadata) == 0:
        st.warning(
            "No index found. Please run `python index_images.py /path/to/images` first."
        )
        return

    search_mode = st.radio("Query type", ["Text", "Image"], horizontal=True)

    device, tokenizer, processor, model = load_siglip_device_and_model()

    query_emb: Optional[np.ndarray] = None
    grounding_text_prompt: Optional[str] = None

    if search_mode == "Text":
        text_query = st.text_input(
            "Text query",
            value="traffic light",
            help="Describe the object you are looking for.",
        )
        if text_query.strip():
            if st.button("Run text search"):
                siglip_query = construct_siglip_query(text_query)
                query_emb = encode_siglip_text(siglip_query, device, tokenizer, model)
                grounding_text_prompt = construct_grounding_dino_text_prompt(text_query)
    else:
        uploaded = st.file_uploader(
            "Upload an image to search",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        grounding_text_prompt = st.text_input(
            "Grounding text prompt",
            value="object",
            help="Text prompt for Grounding DINO (e.g. 'a dog').",
        )
        grounding_text_prompt = construct_grounding_dino_text_prompt(
            grounding_text_prompt
        )
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Query image", width="content")

            if st.button("Run image search"):
                query_emb = encode_image(img, device, processor, model)

    # Perform search and show results
    if query_emb is not None:
        results = search_index(
            query_emb=query_emb,
            index=index,
            metadata=metadata,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        if not results:
            st.warning("No results above the threshold.")
            return

        st.markdown("### Search results")

        # Collect data for download
        download_data = []

        # Display results in rows of 3
        for i in range(0, len(results), 3):
            cols = st.columns(3)
            for j, col in enumerate(cols):
                if i + j < len(results):
                    meta, score = results[i + j]
                    with col:
                        try:
                            # Try Grounding DINO first
                            gd_result = None
                            if grounding_text_prompt:
                                gd_result = get_grounding_dino_results(
                                    image_path=meta.image_path,
                                    text_prompt=grounding_text_prompt,
                                    box_threshold=box_threshold,
                                    text_threshold=text_threshold,
                                )
                                if gd_result is not None:
                                    img, boxes, labels, gd_scores = gd_result
                                    annotated = draw_boxes_on_image(
                                        img, boxes, labels, gd_scores
                                    )
                                    st.image(
                                        annotated,
                                        caption=f"SigLip: {score:.3f}",
                                        width="content",
                                    )

                                    # Add to download data (one row per box)
                                    for box, label, gd_score in zip(
                                        boxes, labels, gd_scores
                                    ):
                                        download_data.append(
                                            {
                                                "image_path": os.path.abspath(
                                                    meta.image_path
                                                ),
                                                "siglip_score": score,
                                                "box_x1": box[0],
                                                "box_y1": box[1],
                                                "box_x2": box[2],
                                                "box_y2": box[3],
                                                "box_score": gd_score,
                                                "box_label": label,
                                            }
                                        )
                                    continue

                            # Fall back to original image with SigLIP score
                            img = Image.open(meta.image_path).convert("RGB")
                            st.image(
                                img, caption=f"SigLip: {score:.3f}", width="content"
                            )

                            # Add to download data (no grounding dino result)
                            download_data.append(
                                {
                                    "image_path": os.path.abspath(meta.image_path),
                                    "siglip_score": score,
                                    "box_x1": None,
                                    "box_y1": None,
                                    "box_x2": None,
                                    "box_y2": None,
                                    "box_score": None,
                                    "box_label": None,
                                }
                            )
                        except Exception:
                            pass

        # Add download button
        if download_data:
            df = pd.DataFrame(download_data)
            parquet_buffer = df.to_parquet(index=False)
            st.download_button(
                label="Download results (parquet)",
                data=parquet_buffer,
                file_name="search_results.parquet",
                mime="application/octet-stream",
            )


if __name__ == "__main__":
    main()
