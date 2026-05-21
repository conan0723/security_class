# Trajectory Analysis (Member 1 — 사도익)

Workspace for trajectory diagnosis: ε-prediction norm, CFG contribution norm,
cross-attention entropy across DDIM timesteps.

**Convention reminder:** timestep 1000 = pure noise (start), timestep 0 = final image (end).
High-risk memorization window currently identified as t < 600.

When saving any generated images, use `src.common.io_schema.save_generation()`
with `method="trajectory_<descriptor>"`.
