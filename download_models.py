#!/usr/bin/env python3
"""
Script to download all required LTX-2 models from HuggingFace.
Run this after 'uv sync --frozen' to set up the models.
"""

import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download, login

# Login if token is provided
if token := os.getenv("HF_TOKEN"):
    login(token)

# Define model downloads
MODELS = {
    "checkpoint": {
        "repo_id": "Lightricks/LTX-2",
        "filename": "ltx-2-19b-dev-fp8.safetensors",
        "local_dir": "models/checkpoints"
    },
    "spatial_upsampler": {
        "repo_id": "Lightricks/LTX-2",
        "filename": "ltx-2-spatial-upscaler-x2-1.0.safetensors",
        "local_dir": "models/upsamplers"
    },
    "temporal_upsampler": {
        "repo_id": "Lightricks/LTX-2",
        "filename": "ltx-2-temporal-upscaler-x2-1.0.safetensors",
        "local_dir": "models/upsamplers"
    },
    "distilled_lora": {
        "repo_id": "Lightricks/LTX-2",
        "filename": "ltx-2-19b-distilled-lora-384.safetensors",
        "local_dir": "models/loras"
    },
    "gemma_text_encoder": {
        "repo_id": "google/gemma-3-12b-it-qat-q4_0-unquantized",
        "local_dir": "models/text_encoders/gemma"
    }
}

def download_models():
    """Download all required models."""
    for name, config in MODELS.items():
        print(f"Downloading {name}...")
        local_dir = Path(config["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)

        if "filename" in config:
            # Single file download
            hf_hub_download(
                repo_id=config["repo_id"],
                filename=config["filename"],
                local_dir=local_dir,
                local_dir_use_symlinks=False
            )
        else:
            # Full repo snapshot
            snapshot_download(
                repo_id=config["repo_id"],
                local_dir=local_dir,
                local_dir_use_symlinks=False
            )
        print(f"Downloaded {name} to {local_dir}")

if __name__ == "__main__":
    download_models()
    print("All models downloaded successfully!")