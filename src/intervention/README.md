# Intervention (Member 2 — 박민호)

Workspace for localized noise injection and windowed CFG modulation.

**Apply interventions by raw timestep value** (e.g., `if t < 600:`), not by step index.
This keeps everyone on the same reference frame as the trajectory analysis.

When saving generated images, use `src.common.io_schema.save_generation()` with:
- `method="noise_injection"` or `method="cfg_modulation"` (or a more specific name)
- Fill in `window_start_t`, `window_end_t`, `cfg_in_window`, `noise_sigma` as applicable
