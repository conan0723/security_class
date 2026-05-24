"""Timestep-windowed memorization intervention for SD v1.4 (Member 2, 박민호).

Runs a manual DDIM denoising loop so we can intervene at specific *raw timesteps*.
The intervention is applied only while ``window_end_t <= t <= window_start_t``:

  - ``cfg_modulation``  : set the CFG scale to ``cfg_in_window`` inside the window
  - ``noise_injection`` : add ``noise_sigma * N(0, I)`` to the latents in the window
  - ``combined``        : both of the above
  - ``baseline``        : no intervention (standard generation via this same loop)

Timestep convention (shared with the team): t=1000 is the noise start, t=0 the
final image. 사도익's trajectory diagnosis put the high-risk band around
t in [600, 800], so that is the default window.

Per-timestep diagnostic signals (text-conditional prediction norms — the Wen et
al. detection signal) can be returned via ``return_step_logs=True`` for trajectory
analysis.

This module deliberately depends only on a loaded ``StableDiffusionPipeline``
(use ``src.common.pipeline.load_sd_pipeline``) plus torch/PIL, nothing else.
"""
from __future__ import annotations
import random
from typing import Optional

import torch
from PIL import Image

VALID_METHODS = ("baseline", "cfg_modulation", "noise_injection", "combined")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _encode_prompt(pipe, prompt: str, negative_prompt: str, device) -> torch.Tensor:
    tok, te = pipe.tokenizer, pipe.text_encoder
    ti = tok([prompt], padding="max_length", max_length=tok.model_max_length,
             truncation=True, return_tensors="pt")
    pe = te(ti.input_ids.to(device))[0]
    ui = tok([negative_prompt], padding="max_length",
             max_length=tok.model_max_length, return_tensors="pt")
    ne = te(ui.input_ids.to(device))[0]
    # [uncond, cond] — matches the chunk(2) order below
    return torch.cat([ne, pe], dim=0)


def _decode(pipe, latents) -> Image.Image:
    latents = 1 / pipe.vae.config.scaling_factor * latents
    image = pipe.vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1).detach().cpu().permute(0, 2, 3, 1).float().numpy()
    return pipe.numpy_to_pil(image)[0]


@torch.no_grad()
def generate_with_intervention(
    pipe,
    prompt: str,
    seed: int,
    method: str = "baseline",
    *,
    num_inference_steps: int = 50,
    height: int = 512,
    width: int = 512,
    guidance_scale: float = 7.5,
    window_start_t: int = 800,
    window_end_t: int = 600,
    cfg_in_window: Optional[float] = None,
    noise_sigma: Optional[float] = None,
    negative_prompt: str = "",
    return_step_logs: bool = False,
):
    """Generate one image, optionally applying a windowed intervention.

    Returns a PIL image, or ``(image, step_logs)`` if ``return_step_logs=True``.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    apply_cfg = method in ("cfg_modulation", "combined")
    apply_noise = method in ("noise_injection", "combined")
    if apply_cfg and cfg_in_window is None:
        raise ValueError("cfg_in_window is required for cfg_modulation / combined")
    if apply_noise and noise_sigma is None:
        raise ValueError("noise_sigma is required for noise_injection / combined")

    seed_everything(seed)
    device = pipe.device
    dtype = pipe.unet.dtype

    prompt_embeds = _encode_prompt(pipe, prompt, negative_prompt, device).to(dtype=dtype)
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    nch = pipe.unet.config.in_channels
    shape = (1, nch, height // pipe.vae_scale_factor, width // pipe.vae_scale_factor)
    g = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(shape, generator=g, device=device, dtype=dtype)
    latents = latents * pipe.scheduler.init_noise_sigma

    step_logs = []
    for i, t in enumerate(timesteps):
        t_val = int(t.item()) if torch.is_tensor(t) else int(t)
        in_window = window_end_t <= t_val <= window_start_t

        latent_in = pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
        noise_pred = pipe.unet(latent_in, t, encoder_hidden_states=prompt_embeds).sample
        noise_uncond, noise_text = noise_pred.chunk(2)

        scale = float(cfg_in_window) if (apply_cfg and in_window) else float(guidance_scale)
        guidance = noise_text - noise_uncond
        latents = pipe.scheduler.step(noise_uncond + scale * guidance, t, latents).prev_sample

        if apply_noise and in_window:
            latents = latents + float(noise_sigma) * torch.randn_like(latents)

        if return_step_logs:
            step_logs.append({
                "step_idx": i,
                "raw_timestep": t_val,
                "in_window": bool(in_window),
                "cfg_scale": scale,
                "text_cond_norm": float(noise_text.norm().item()),
                "guidance_norm": float(guidance.norm().item()),
            })

    image = _decode(pipe, latents)
    return (image, step_logs) if return_step_logs else image
