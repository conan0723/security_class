"""Smoke test for the evaluation pipeline.

Verifies end-to-end plumbing without needing the real SSCD checkpoint or the
~4GB CLIP ViT-G-14 weights:
  - SSCD is skipped via --skip_sscd
  - CLIP is monkey-patched to return a deterministic fake score

Run from repo root:
    pytest tests/test_eval_smoke.py -v
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

# Ensure repo root is on sys.path when running pytest from anywhere
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_dummy_png(path: Path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path)


def _write_jsonl(path: Path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


@pytest.fixture
def fake_workspace(tmp_path, monkeypatch):
    """Create a fake repo layout in tmp_path with prompts, references, generations.

    Yields the tmp_path (CWD is changed to it for the duration of the test).
    """
    # configs/prompts
    mem_entries = [
        {"prompt_id": "mem_001", "prompt": "a cat sitting on a mat",
         "source": "test", "reference_image_path": "data/references/mem_001.png"},
        {"prompt_id": "mem_002", "prompt": "a dog playing in the park",
         "source": "test", "reference_image_path": "data/references/mem_002.png"},
    ]
    norm_entries = [
        {"prompt_id": "norm_001", "prompt": "a sunset over mountains", "source": "test"},
        {"prompt_id": "norm_002", "prompt": "a futuristic city", "source": "test"},
    ]
    _write_jsonl(tmp_path / "configs/prompts/memorized.jsonl", mem_entries)
    _write_jsonl(tmp_path / "configs/prompts/normal.jsonl", norm_entries)

    # data/references — dummy PNGs for memorized prompts
    _make_dummy_png(tmp_path / "data/references/mem_001.png", (200, 100, 50))
    _make_dummy_png(tmp_path / "data/references/mem_002.png", (50, 100, 200))

    # results/test_method — 2 seeds per prompt × 4 prompts = 8 generations
    seeds = [42, 123]
    all_entries = mem_entries + norm_entries
    for entry in all_entries:
        for seed in seeds:
            out_dir = tmp_path / f"results/test_method/{entry['prompt_id']}_seed{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            _make_dummy_png(out_dir / "image.png", ((seed * 3) % 256, (seed * 5) % 256, (seed * 7) % 256))
            cfg = {
                "method": "test_method",
                "prompt_id": entry["prompt_id"],
                "prompt_text": entry["prompt"],
                "seed": seed,
                "model": "CompVis/stable-diffusion-v1-4",
                "scheduler": "DDIM",
                "num_inference_steps": 50,
                "guidance_scale": 7.5,
            }
            with open(out_dir / "config.json", "w") as f:
                json.dump(cfg, f)

    monkeypatch.chdir(tmp_path)
    yield tmp_path


def _patch_clip(monkeypatch):
    """Replace heavy CLIP loading + scoring with deterministic fakes."""
    import src.evaluation.clip_score as clip_mod

    def fake_get_clip(device="cuda"):
        return ("FAKE_MODEL", "FAKE_PREPROCESS", "FAKE_TOKENIZER")

    def fake_compute_clip_score(image, prompt, device="cuda"):
        # deterministic pseudo-score: depends only on prompt length
        return 0.20 + (len(prompt) % 13) * 0.01

    monkeypatch.setattr(clip_mod, "get_clip", fake_get_clip)
    monkeypatch.setattr(clip_mod, "compute_clip_score", fake_compute_clip_score)
    # run_eval imports `compute_clip_score` / `get_clip` inside its functions,
    # so the lookup happens after this patch is applied.


def test_smoke_eval_pipeline_with_skip_sscd(fake_workspace, monkeypatch):
    _patch_clip(monkeypatch)

    from src.evaluation.run_eval import main as run_eval_main

    exit_code = run_eval_main([
        "--results_dir", "results/test_method",
        "--skip_sscd",
        "--device", "cpu",
    ])
    assert exit_code == 0

    per_image_csv = fake_workspace / "results/test_method/eval_per_image.csv"
    summary_csv = fake_workspace / "results/test_method/eval_summary.csv"
    assert per_image_csv.exists(), "eval_per_image.csv was not written"
    assert summary_csv.exists(), "eval_summary.csv was not written"

    per_image = pd.read_csv(per_image_csv)
    assert len(per_image) == 8, f"expected 8 rows, got {len(per_image)}"

    # CLIP scores are populated for every row
    assert per_image["clip_score"].notna().all(), "some CLIP scores are NaN"

    # SSCD is skipped → column exists but all NaN/None
    assert "sscd_similarity" in per_image.columns
    assert per_image["sscd_similarity"].isna().all(), \
        "SSCD column should be empty when --skip_sscd is set"

    # Summary has one row per (method, prompt_type)
    summary = pd.read_csv(summary_csv)
    prompt_types = set(summary["prompt_type"].tolist())
    assert prompt_types == {"memorized", "normal"}, \
        f"expected both prompt types in summary, got {prompt_types}"
    assert (summary["method"] == "test_method").all()
    assert (summary["n"] == 4).all(), "each (method, prompt_type) should have 4 generations"


def test_smoke_no_generations_exits_cleanly(tmp_path, monkeypatch):
    # Empty results dir → should exit 0 with a message, not crash
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/empty_method").mkdir(parents=True)

    # Stub CLIP imports so they don't fire (they shouldn't, but be safe)
    _patch_clip(monkeypatch)

    from src.evaluation.run_eval import main as run_eval_main
    exit_code = run_eval_main([
        "--results_dir", "results/empty_method",
        "--skip_sscd",
        "--device", "cpu",
    ])
    assert exit_code == 0
