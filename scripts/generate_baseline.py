"""Generate no-mitigation baseline images for all (prompt, seed) pairs.

Reads configs/prompts/*.jsonl, generates one image per (prompt, seed) using the
shared SD pipeline, saves via the shared io_schema.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from src.common.pipeline import load_sd_pipeline, DEFAULT_NUM_STEPS, DEFAULT_GUIDANCE_SCALE
from src.common.seeds import FIXED_SEEDS
from src.common.io_schema import GenerationConfig, save_generation

PROMPTS_DIR = Path("configs/prompts")


def load_prompts(jsonl_path: Path):
    prompts = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompts.append(json.loads(line))
    return prompts


def main():
    pipe = load_sd_pipeline()
    for fname in ["memorized.jsonl", "normal.jsonl"]:
        for p in load_prompts(PROMPTS_DIR / fname):
            if "EXAMPLE" in p["prompt_id"]:
                continue   # skip placeholder
            for seed in FIXED_SEEDS:
                g = torch.Generator(device="cuda").manual_seed(seed)
                image = pipe(
                    p["prompt"],
                    num_inference_steps=DEFAULT_NUM_STEPS,
                    guidance_scale=DEFAULT_GUIDANCE_SCALE,
                    generator=g,
                ).images[0]
                cfg = GenerationConfig(
                    method="baseline",
                    prompt_id=p["prompt_id"],
                    prompt_text=p["prompt"],
                    seed=seed,
                )
                save_generation(image, cfg)
                print(f"Saved baseline: {p['prompt_id']} seed={seed}")


if __name__ == "__main__":
    main()
