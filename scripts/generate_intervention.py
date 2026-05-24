"""Generate windowed-intervention images for every (prompt, seed, method) and
save them via the shared io_schema so the eval pipeline can pick them up.

Outputs land in: results/{method}/{prompt_id}_seed{seed}/  (image.png + config.json)

Methods (saved under these names):
    baseline         no intervention
    cfg_modulation   CFG -> cfg_in_window inside [window_end_t, window_start_t]
    noise_injection  + noise_sigma * N(0,I) to latents inside the window
    combined         both

Default window is t in [600, 800] (사도익's diagnosis).

Usage:
    python -m scripts.generate_intervention
    python -m scripts.generate_intervention --methods baseline combined
    python -m scripts.generate_intervention --max_prompts 5 --seeds 42 123   # quick test
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from src.common.pipeline import load_sd_pipeline, DEFAULT_NUM_STEPS, DEFAULT_GUIDANCE_SCALE
from src.common.seeds import FIXED_SEEDS
from src.common.io_schema import GenerationConfig, save_generation
from src.intervention.windowed_intervention import generate_with_intervention

PROMPTS_DIR = Path("configs/prompts")

# --- intervention hyperparameters (사도익's 800-600 window) ---
WINDOW_START_T = 800
WINDOW_END_T = 600
CFG_IN_WINDOW = 4.0
NOISE_SIGMA = 0.3

METHOD_PARAMS = {
    "baseline":        dict(cfg_in_window=None,          noise_sigma=None),
    "cfg_modulation":  dict(cfg_in_window=CFG_IN_WINDOW, noise_sigma=None),
    "noise_injection": dict(cfg_in_window=None,          noise_sigma=NOISE_SIGMA),
    "combined":        dict(cfg_in_window=CFG_IN_WINDOW, noise_sigma=NOISE_SIGMA),
}


def load_prompts(path: Path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHOD_PARAMS),
                    choices=list(METHOD_PARAMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=FIXED_SEEDS)
    ap.add_argument("--max_prompts", type=int, default=None,
                    help="limit prompts per file (quick test)")
    ap.add_argument("--skip_existing", action="store_true", default=True)
    args = ap.parse_args()

    prompts = (load_prompts(PROMPTS_DIR / "memorized.jsonl")
               + load_prompts(PROMPTS_DIR / "normal.jsonl"))
    prompts = [p for p in prompts if "EXAMPLE" not in p["prompt_id"]]
    if args.max_prompts:
        mem = [p for p in prompts if p["prompt_id"].startswith("mem")][:args.max_prompts]
        nor = [p for p in prompts if p["prompt_id"].startswith("norm")][:args.max_prompts]
        prompts = mem + nor

    n = len(prompts) * len(args.seeds) * len(args.methods)
    print(f"Planned: {n} generations "
          f"({len(prompts)} prompts x {len(args.seeds)} seeds x {len(args.methods)} methods)")

    pipe = load_sd_pipeline()

    for p in prompts:
        is_mem = p["prompt_id"].startswith("mem")
        for seed in args.seeds:
            for method in args.methods:
                out_dir = Path("results") / method / f"{p['prompt_id']}_seed{seed}"
                if args.skip_existing and (out_dir / "image.png").exists():
                    continue
                params = METHOD_PARAMS[method]
                # window fields are recorded as None for baseline
                ws = None if method == "baseline" else WINDOW_START_T
                we = None if method == "baseline" else WINDOW_END_T
                image = generate_with_intervention(
                    pipe, p["prompt"], seed, method,
                    num_inference_steps=DEFAULT_NUM_STEPS,
                    guidance_scale=DEFAULT_GUIDANCE_SCALE,
                    window_start_t=WINDOW_START_T, window_end_t=WINDOW_END_T,
                    cfg_in_window=params["cfg_in_window"], noise_sigma=params["noise_sigma"],
                )
                cfg = GenerationConfig(
                    method=method,
                    prompt_id=p["prompt_id"],
                    prompt_text=p["prompt"],
                    seed=seed,
                    window_start_t=ws,
                    window_end_t=we,
                    cfg_in_window=params["cfg_in_window"],
                    noise_sigma=params["noise_sigma"],
                    notes="memorized" if is_mem else "normal",
                )
                save_generation(image, cfg)
                print(f"saved {method:15s} {p['prompt_id']} seed={seed}")

    print("Done. Outputs under results/. Point eval at e.g. results/combined")


if __name__ == "__main__":
    main()
