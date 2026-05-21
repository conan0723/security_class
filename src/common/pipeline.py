"""Shared SD v1.4 pipeline loader. All team members MUST use this to ensure
identical model configuration across trajectory / intervention / evaluation."""
from __future__ import annotations
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

MODEL_ID = "CompVis/stable-diffusion-v1-4"


def load_sd_pipeline(device: str = "cuda", dtype: torch.dtype = torch.float16):
    """Load Stable Diffusion v1.4 with DDIM scheduler.

    Returns a StableDiffusionPipeline configured identically for everyone.
    """
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    return pipe


DEFAULT_NUM_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 7.5
