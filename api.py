#!/usr/bin/env python3
"""
FastAPI server for LTX-2 text-to-video generation.
Run with: python api.py
"""

import asyncio
import base64
import io
import tempfile
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline

app = FastAPI(title="LTX-2 Text-to-Video API", version="1.0.0")

# Global pipeline instance
pipeline = None

class VideoRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    seed: Optional[int] = 42
    enhance_prompt: Optional[bool] = False

def load_pipeline():
    """Load the LTX-2 pipeline."""
    global pipeline
    if pipeline is not None:
        return pipeline

    # Model paths (adjust if needed)
    checkpoint_path = "models/checkpoints/ltx-2-19b-dev-fp8.safetensors"
    distilled_lora_path = "models/loras/ltx-2-19b-distilled-lora-384.safetensors"
    spatial_upsampler_path = "models/upsamplers/ltx-2-spatial-upscaler-x2-1.0.safetensors"
    gemma_root = "models/text_encoders/gemma"

    # Check if models exist
    for path in [checkpoint_path, distilled_lora_path, spatial_upsampler_path, gemma_root]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found: {path}. Run 'python download_models.py' first.")

    # LoRA configurations
    distilled_lora = [LoraPathStrengthAndSDOps(
        path=distilled_lora_path,
        strength=1.0,
        sd_ops=[]
    )]

    # Initialize pipeline
    pipeline = TI2VidTwoStagesPipeline(
        checkpoint_path=checkpoint_path,
        distilled_lora=distilled_lora,
        spatial_upsampler_path=spatial_upsampler_path,
        gemma_root=gemma_root,
        loras=[],
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    return pipeline

@app.on_event("startup")
async def startup_event():
    """Load pipeline on startup."""
    load_pipeline()

@app.post("/generate-video")
def generate_video(request: VideoRequest):
    """
    Generate video from text prompt.
    Returns MP4 video as streaming response.
    """
    try:
        pipe = load_pipeline()

        # Parameters for 8-second, 9:16 video
        height = 1024  # 9:16 aspect ratio
        width = 576
        num_frames = 192  # 24 fps * 8 seconds
        frame_rate = 24.0
        num_inference_steps = 40

        # Guider parameters
        video_guider_params = MultiModalGuiderParams(
            guidance_scale=3.0,
            num_steps=num_inference_steps
        )
        audio_guider_params = MultiModalGuiderParams(
            guidance_scale=3.0,
            num_steps=num_inference_steps
        )

        # Generate video
        video_iterator, audio_tensor = pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt or "",
            seed=request.seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            num_inference_steps=num_inference_steps,
            video_guider_params=video_guider_params,
            audio_guider_params=audio_guider_params,
            images=[],  # No image conditioning
            enhance_prompt=request.enhance_prompt
        )

        # Collect video frames
        video_frames = []
        for frame in video_iterator:
            video_frames.append(frame.cpu())

        if not video_frames:
            raise HTTPException(status_code=500, detail="No video frames generated")

        # Stack frames
        video_tensor = torch.stack(video_frames)

        # Encode to MP4
        from ltx_pipelines.utils.media_io import encode_video

        # Create temporary file for output
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
            output_path = tmp_file.name

        # Encode video with audio
        encode_video(
            video=video_tensor,
            audio=audio_tensor,
            output_path=output_path,
            fps=frame_rate
        )

        # Read the file and return as streaming response
        def video_stream():
            with open(output_path, 'rb') as f:
                yield from f
            # Clean up
            Path(output_path).unlink(missing_ok=True)

        return StreamingResponse(
            video_stream(),
            media_type="video/mp4",
            headers={"Content-Disposition": "attachment; filename=generated_video.mp4"}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Health check."""
    return {"message": "LTX-2 Text-to-Video API is running"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)