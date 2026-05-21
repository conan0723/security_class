# Diffusion Memorization Mitigation (Team Project)

Studying and mitigating memorization in Stable Diffusion v1.4 via timestep-targeted interventions.

## Team
- **Member 1 (사도익)** — Trajectory diagnosis & analysis (`src/trajectory/`)
- **Member 2 (박민호)** — Intervention implementation (`src/intervention/`)
- **Member 3 (박찬민)** — Evaluation & benchmarking (`src/evaluation/`)

## Shared conventions (read before writing code)

### Model
- `CompVis/stable-diffusion-v1-4`, DDIM scheduler, 50 steps, guidance scale 7.5
- Load via `src.common.pipeline.load_sd_pipeline()` — do NOT roll your own

### Timestep convention
- **t = 1000** → pure noise (start of denoising)
- **t = 0** → final image (end)
- High-risk memorization window: **t < 600** (last ~30 DDIM steps)
- Always condition interventions on the raw timestep value `t`, not the step index

### Seeds
- Use `src.common.seeds.FIXED_SEEDS = [42, 123, 456, 789]`

### Prompts
- Defined in `configs/prompts/memorized.jsonl` and `configs/prompts/normal.jsonl`
- Reference by `prompt_id` — do NOT pass raw prompt strings around between modules

### Saving generated images
Always call `src.common.io_schema.save_generation(image, config)`. This guarantees:
```
results/{method}/{prompt_id}_seed{seed}/
    image.png
    config.json
```
and lets the evaluation pipeline pick everything up automatically.

## Setup
```bash
pip install -r requirements.txt
# Download SSCD checkpoint:
wget https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_large.torchscript.pt
python scripts/verify_env.py
```

## Generate baseline
```bash
python scripts/generate_baseline.py
```

## Run evaluation
```bash
python -m src.evaluation.run_eval --results_dir results/baseline
python -m src.evaluation.run_eval --results_dir results/intervention/<method_name>
```
