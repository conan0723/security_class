# Reference Images

Place memorized prompt reference images here, named to match the `reference_image_path`
field in `configs/prompts/memorized.jsonl`.

Each memorized-prompt entry's `reference_image_path` is the **original** image the model
is known to have memorized. The evaluation pipeline uses SSCD to compare generated images
against these references to measure attack success rate.

Naming convention: `{prompt_id}.png` (e.g., `mem_001.png` for `prompt_id="mem_001"`).

These files are **not** committed to git (see `.gitignore`). Each team member must place
the references locally before running evaluation.
