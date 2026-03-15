#!/usr/bin/env python3
"""
Standalone indexing script for Open Vocabulary Object Mining.
Run this script from the command line to index images without starting the Streamlit app.

Usage:
    python index_images.py /path/to/images
    python index_images.py /path/to/images --output-dir /path/to/index
"""

import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import SiglipImageProcessor, SiglipModel

from utils import encode_images_batch

# Configuration
SIGLIP_MODEL_NAME = "google/siglip-so400m-patch14-384"
CHUNK_SIZE = 100
BATCH_SIZE = 32
MANIFEST_FILENAME = "manifest.json"
CHUNKS_SUBDIR = "chunks"
DEFAULT_INDEX_DIR = "./index_data"


@dataclass
class RegionMetadata:
    image_path: str
    region_type: str
    row: int
    col: int


def get_index_paths(index_dir: str) -> Tuple[str, str, str, str, str, str]:
    """Resolve the index directory and related file paths."""
    embeddings_file = os.path.join(index_dir, "embeddings.npy")
    metadata_file = os.path.join(index_dir, "metadata.jsonl")
    faiss_index_file = os.path.join(index_dir, "index.faiss")
    manifest_file = os.path.join(index_dir, MANIFEST_FILENAME)
    chunks_dir = os.path.join(index_dir, CHUNKS_SUBDIR)
    return (
        index_dir,
        embeddings_file,
        metadata_file,
        faiss_index_file,
        manifest_file,
        chunks_dir,
    )


def load_model():
    """Load SigLIP model and processor."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    processor = SiglipImageProcessor.from_pretrained(SIGLIP_MODEL_NAME)
    model = SiglipModel.from_pretrained(SIGLIP_MODEL_NAME).to(device)
    model.eval()
    return device, processor, model


def iter_image_files(folder: str) -> List[str]:
    """Iterate over image files in a folder."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = []
    for root, _, filenames in os.walk(folder):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in exts:
                files.append(os.path.join(root, name))
    return files


def grid_crops(
    image: Image.Image, grid_size: int
) -> List[Tuple[Image.Image, int, int]]:
    """Return list of (crop, row, col) for a grid_size x grid_size split."""
    w, h = image.size
    cell_w = w // grid_size
    cell_h = h // grid_size
    crops: List[Tuple[Image.Image, int, int]] = []
    for r in range(grid_size):
        for c in range(grid_size):
            left = c * cell_w
            upper = r * cell_h
            right = (c + 1) * cell_w if c < grid_size - 1 else w
            lower = (r + 1) * cell_h if r < grid_size - 1 else h
            crops.append((image.crop((left, upper, right, lower)), r, c))
    return crops


def build_index(image_folder: str, index_dir: str) -> None:
    """Build the image index."""
    print(f"Indexing images from: {image_folder}")
    print(f"Output directory: {index_dir}")

    (
        _,
        _,
        metadata_file,
        faiss_index_file,
        manifest_file,
        chunks_dir,
    ) = get_index_paths(index_dir)

    os.makedirs(index_dir, exist_ok=True)
    os.makedirs(chunks_dir, exist_ok=True)

    device, processor, model = load_model()

    image_paths = iter_image_files(image_folder)
    if not image_paths:
        print("ERROR: No images found in the selected folder.")
        sys.exit(1)

    print(f"Found {len(image_paths)} images")

    # Handle manifest for resumable, chunked indexing.
    manifest_data: Optional[Dict] = None
    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
        except Exception:
            manifest_data = None

        if manifest_data is not None:
            if (
                manifest_data.get("image_paths") != image_paths
                or manifest_data.get("chunk_size") != CHUNK_SIZE
            ):
                shutil.rmtree(index_dir, ignore_errors=True)
                os.makedirs(index_dir, exist_ok=True)
                os.makedirs(chunks_dir, exist_ok=True)
                manifest_data = None

    if manifest_data is None:
        manifest_data = {"image_paths": image_paths, "chunk_size": CHUNK_SIZE}
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f)

    image_paths = manifest_data["image_paths"]
    total_images = len(image_paths)
    if total_images == 0:
        print("ERROR: No images found in the selected folder.")
        sys.exit(1)

    num_chunks = math.ceil(total_images / CHUNK_SIZE)

    def chunk_paths(chunk_id: int) -> Tuple[str, str]:
        emb_path = os.path.join(chunks_dir, f"embeddings_chunk_{chunk_id:05d}.npy")
        meta_path = os.path.join(chunks_dir, f"metadata_chunk_{chunk_id:05d}.jsonl")
        return emb_path, meta_path

    # Determine how many chunks are already fully processed.
    completed_chunks = 0
    for chunk_id in range(num_chunks):
        emb_path, meta_path = chunk_paths(chunk_id)
        if os.path.exists(emb_path) and os.path.exists(meta_path):
            completed_chunks += 1
        else:
            break

    processed_images = completed_chunks * CHUNK_SIZE

    if total_images > 0:
        print(
            f"Indexed {processed_images}/{total_images} images "
            f"(resuming from chunk {completed_chunks}/{num_chunks})"
        )

    # Process remaining chunks with batch processing.
    for chunk_id in tqdm(range(completed_chunks, num_chunks), desc="Processing chunks"):
        chunk_start = chunk_id * CHUNK_SIZE
        chunk_end = min(total_images, (chunk_id + 1) * CHUNK_SIZE)
        chunk_embeddings: List[np.ndarray] = []
        emb_path, meta_path = chunk_paths(chunk_id)

        # First pass: collect all images and their metadata
        batch_images: List[Image.Image] = []
        batch_metadata: List[Dict] = []

        for idx in range(chunk_start, chunk_end):
            path = image_paths[idx]
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:
                print(f"Failed to open image {path}: {e}")
                continue

            # Add global image
            batch_images.append(img)
            batch_metadata.append(
                {
                    "image_path": path,
                    "region_type": "global",
                    "row": 0,
                    "col": 0,
                }
            )

            # Add 2x2 grid crops
            for crop, r, c in grid_crops(img, grid_size=2):
                batch_images.append(crop)
                batch_metadata.append(
                    {
                        "image_path": path,
                        "region_type": "2x2",
                        "row": r,
                        "col": c,
                    }
                )

            # Add 3x3 grid crops
            for crop, r, c in grid_crops(img, grid_size=3):
                batch_images.append(crop)
                batch_metadata.append(
                    {
                        "image_path": path,
                        "region_type": "3x3",
                        "row": r,
                        "col": c,
                    }
                )

            processed_images += 1

        # Process in batches
        with open(meta_path, "w", encoding="utf-8") as metadata_f:
            for i in range(0, len(batch_images), BATCH_SIZE):
                batch = batch_images[i : i + BATCH_SIZE]
                meta_batch = batch_metadata[i : i + BATCH_SIZE]

                # Encode batch
                embeds = encode_images_batch(batch, device, processor, model)

                # Append embeddings and write metadata
                for emb, meta in zip(embeds, meta_batch):
                    chunk_embeddings.append(emb)
                    metadata_f.write(json.dumps(meta) + "\n")

        # Save this chunk's embeddings as it completes.
        if chunk_embeddings:
            embeddings_chunk = np.stack(chunk_embeddings).astype("float32")
            np.save(emb_path, embeddings_chunk)

        print(
            f"Processed chunk {chunk_id + 1}/{num_chunks}: "
            f"{processed_images}/{total_images} images"
        )

    # After all chunks are processed, combine everything into a single index
    all_embeddings: List[np.ndarray] = []
    with open(metadata_file, "w", encoding="utf-8") as meta_out:
        for chunk_id in range(num_chunks):
            emb_path, meta_path = chunk_paths(chunk_id)
            if not (os.path.exists(emb_path) and os.path.exists(meta_path)):
                print(
                    "ERROR: Indexing did not finish correctly; some chunk files are missing."
                )
                sys.exit(1)

            emb_chunk = np.load(emb_path).astype("float32")
            all_embeddings.append(emb_chunk)

            with open(meta_path, "r", encoding="utf-8") as meta_in:
                for line in meta_in:
                    meta_out.write(line)

    if not all_embeddings:
        print("ERROR: No embeddings were generated.")
        sys.exit(1)

    # Stack all chunk embeddings into a single array
    embeddings = np.concatenate(all_embeddings, axis=0).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, faiss_index_file)

    # Clean up per-chunk files.
    for chunk_id in range(num_chunks):
        emb_path, meta_path = chunk_paths(chunk_id)
        try:
            os.remove(emb_path)
        except FileNotFoundError:
            pass
        try:
            os.remove(meta_path)
        except FileNotFoundError:
            pass
    try:
        os.rmdir(chunks_dir)
    except OSError:
        pass

    print(
        f"Index built with {embeddings.shape[0]} vectors. "
        f"Saved to {index_dir} (including a FAISS index file)."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Index images with SigLIP for Open Vocabulary Object Mining"
    )
    parser.add_argument(
        "image_folder",
        help="Path to the folder containing images to index",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=DEFAULT_INDEX_DIR,
        help=f"Output directory for the index (default: {DEFAULT_INDEX_DIR})",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.image_folder):
        print(f"ERROR: Image folder does not exist: {args.image_folder}")
        sys.exit(1)

    build_index(args.image_folder, args.output_dir)


if __name__ == "__main__":
    main()
