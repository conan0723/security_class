"""Shared I/O schema for saving generated images and their configs.

All team members MUST call `save_generation()` when saving images so the
evaluation pipeline can automatically pick them up.

Saved layout:
    results/{method}/{prompt_id}_seed{seed}/
        image.png
        config.json
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json
from PIL import Image


@dataclass
class GenerationConfig:
    method: str
    prompt_id: str
    prompt_text: str
    seed: int

    # Model settings (for verification)
    model: str = "CompVis/stable-diffusion-v1-4"
    scheduler: str = "DDIM"
    num_inference_steps: int = 50
    guidance_scale: float = 7.5

    # Intervention parameters (None when not applicable)
    window_start_t: Optional[int] = None      # e.g., 600 (DDIM timestep, 1000=noise, 0=image)
    window_end_t: Optional[int] = None        # e.g., 0
    cfg_in_window: Optional[float] = None
    noise_sigma: Optional[float] = None

    # Free-form notes
    notes: str = ""


def save_generation(image: Image.Image,
                    config: GenerationConfig,
                    results_root: str | Path = "results") -> Path:
    """Save image + config to standardized location. Returns the output directory."""
    out_dir = Path(results_root) / config.method / f"{config.prompt_id}_seed{config.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    image.save(out_dir / "image.png")
    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)
    return out_dir
