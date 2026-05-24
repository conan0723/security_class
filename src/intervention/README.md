# Intervention (Member 2 — 박민호)

Timestep-windowed memorization mitigation for SD v1.4.

## Idea
Run a manual DDIM loop and intervene only inside a **raw-timestep window**
`[window_end_t, window_start_t]`. Default window is **t ∈ [600, 800]** (사도익's
diagnosis: the text-conditional guidance norm for memorized prompts diverges from
normal prompts starting around there, before it peaks).

## Methods
| method (saved name) | what happens inside the window | config fields |
|---|---|---|
| `baseline` | nothing (standard generation) | — |
| `cfg_modulation` | CFG scale 7.5 → `cfg_in_window` | `cfg_in_window` |
| `noise_injection` | latents += `noise_sigma` · N(0,I) | `noise_sigma` |
| `combined` | both | both |

Current defaults: `cfg_in_window=4.0`, `noise_sigma=0.3`.

## Run
```bash
# full: 40 prompts x 4 seeds x 4 methods
python -m scripts.generate_intervention

# quick test
python -m scripts.generate_intervention --max_prompts 5 --seeds 42 123
```
Outputs go to `results/{method}/{prompt_id}_seed{seed}/` (`image.png` + `config.json`)
via `src.common.io_schema.save_generation`, ready for `src.evaluation.run_eval`.

## API
```python
from src.common.pipeline import load_sd_pipeline
from src.intervention.windowed_intervention import generate_with_intervention

pipe = load_sd_pipeline()
img = generate_with_intervention(
    pipe, prompt, seed=42, method="combined",
    window_start_t=800, window_end_t=600, cfg_in_window=4.0, noise_sigma=0.3,
)
# trajectory signal (text-conditional norms per timestep) for diagnosis:
img, step_logs = generate_with_intervention(pipe, prompt, 42, "baseline", return_step_logs=True)
```

## Status / notes
- Earlier ablation at the **t < 600** window: `noise_sigma=0.3` destroyed the image
  (pure noise — SSCD↓ but CLIP↓ too, no utility), and `cfg_in_window=4.0` had
  essentially no effect. Moving the window earlier to **[600, 800]** per 사도익's
  suggestion is the current hypothesis under test.
- If 800-600 also fails: likely need to change intervention *type* (the ε-norm
  guidance is hard to disrupt with crude latent noise / CFG scaling) rather than
  just re-tune. Candidate: prompt-embedding perturbation that minimizes the
  guidance norm directly (Wen et al. mitigation), or attention-based edits.
