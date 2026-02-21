#!/usr/bin/env python3
"""
CLI for LTX-2 text-to-video generation.
Usage: python cli.py "your prompt here"
"""

import argparse
import sys
from pathlib import Path

import torch

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LoraPathStrengthAndSDOps
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline

def load_pipeline():
    """Load the LTX-2 pipeline."""
    # Model paths (adjust if needed)
    checkpoint_path = "models/checkpoints/ltx-2-19b-dev-fp8.safetensors"
    distilled_lora_path = "models/loras/ltx-2-19b-distilled-lora-384.safetensors"
    spatial_upsampler_path = "models/upsamplers/ltx-2-spatial-upscaler-x2-1.0.safetensors"
    gemma_root = "models/text_encoders/gemma"

    # Check if models exist
    for path in [checkpoint_path, distilled_lora_path, spatial_upsampler_path, gemma_root]:
        if not Path(path).exists():
            print(f"Error: Model not found: {path}")
            print("Run 'python download_models.py' first.")
            sys.exit(1)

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

def main():
    parser = argparse.ArgumentParser(description="Generate video from text prompt using LTX-2")
    parser.add_argument("prompt", help="Text prompt for video generation")
    parser.add_argument("--negative-prompt", default="", help="Negative prompt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", default="output.mp4", help="Output video file path")
    parser.add_argument("--enhance-prompt", action="store_true", help="Enhance the prompt")

    args = parser.parse_args()

    print(f"Loading LTX-2 pipeline...")
    pipe = load_pipeline()

    print(f"Generating video for prompt: {args.prompt}")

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
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        height=height,
        width=width,
        num_frames=num_frames,
        frame_rate=frame_rate,
        num_inference_steps=num_inference_steps,
        video_guider_params=video_guider_params,
        audio_guider_params=audio_guider_params,
        images=[],  # No image conditioning
        enhance_prompt=args.enhance_prompt
    )

    # Collect video frames
    video_frames = []
    for frame in video_iterator:
        video_frames.append(frame.cpu())

    if not video_frames:
        print("Error: No video frames generated")
        sys.exit(1)

    # Stack frames
    video_tensor = torch.stack(video_frames)

    # Encode to MP4
    from ltx_pipelines.utils.media_io import encode_video

    print(f"Saving video to {args.output}")
    encode_video(
        video=video_tensor,
        audio=audio_tensor,
        output_path=args.output,
        fps=frame_rate
    )

    print(f"Video saved successfully to {args.output}")

if __name__ == "__main__":
    main()
