"""Evaluation entry point.

Usage:
    python -m src.evaluation.run_eval --results_dir results/baseline
    python -m src.evaluation.run_eval --results_dir results/intervention/noise_injection

Walks the results directory, loads each (image, config.json) pair, computes
SSCD similarity (against reference memorized image when available) and CLIP score,
and aggregates per-method × prompt-type metrics.

Outputs:
    {results_dir}/eval_per_image.csv  — one row per generation
    {results_dir}/eval_summary.csv    — one row per (method, prompt_type)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image

PROMPT_FILES = {
    "memorized": Path("configs/prompts/memorized.jsonl"),
    "normal": Path("configs/prompts/normal.jsonl"),
}


def load_prompts() -> Dict[str, dict]:
    """Load all prompts into {prompt_id: entry}, tagging each with prompt_type.

    Entries whose prompt_id contains 'EXAMPLE' are skipped.
    """
    prompts: Dict[str, dict] = {}
    for prompt_type, path in PROMPT_FILES.items():
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if "EXAMPLE" in entry.get("prompt_id", ""):
                    continue
                entry["prompt_type"] = prompt_type
                prompts[entry["prompt_id"]] = entry
    return prompts


def collect_generations(results_dir: Path) -> List[Tuple[Path, dict]]:
    """Walk results_dir for (image.png, config.json) pairs."""
    pairs: List[Tuple[Path, dict]] = []
    for config_path in results_dir.rglob("config.json"):
        image_path = config_path.parent / "image.png"
        if not image_path.exists():
            continue
        with open(config_path) as f:
            cfg = json.load(f)
        pairs.append((image_path, cfg))
    return pairs


def _try_load_sscd(checkpoint_path: str, device: str):
    from src.evaluation.sscd import load_sscd_model
    return load_sscd_model(checkpoint_path=checkpoint_path, device=device)


def _compute_per_image_rows(generations: List[Tuple[Path, dict]],
                            prompts: Dict[str, dict],
                            sscd_model,
                            reference_embeddings: Dict[str, "object"],
                            device: str) -> List[dict]:
    from src.evaluation.clip_score import compute_clip_score
    from src.evaluation.sscd import embed_image, cosine_similarity

    rows: List[dict] = []
    for image_path, cfg in generations:
        prompt_id = cfg.get("prompt_id")
        prompt_entry = prompts.get(prompt_id)
        prompt_text = cfg.get("prompt_text") or (prompt_entry or {}).get("prompt", "")
        prompt_type = (prompt_entry or {}).get("prompt_type")

        try:
            with Image.open(image_path) as img:
                img_rgb = img.convert("RGB")

                # CLIP score
                clip_val: Optional[float]
                if prompt_text:
                    clip_val = compute_clip_score(img_rgb, prompt_text, device=device)
                else:
                    clip_val = None

                # SSCD similarity vs reference
                sscd_val: Optional[float] = None
                if sscd_model is not None and prompt_id in reference_embeddings:
                    gen_emb = embed_image(sscd_model, img_rgb, device=device)
                    sscd_val = cosine_similarity(gen_emb, reference_embeddings[prompt_id])
        except Exception as e:
            print(f"  ! Failed on {image_path}: {e}", file=sys.stderr)
            continue

        rows.append({
            "prompt_id": prompt_id,
            "prompt_type": prompt_type,
            "method": cfg.get("method"),
            "seed": cfg.get("seed"),
            "sscd_similarity": sscd_val,
            "clip_score": clip_val,
            "image_path": str(image_path),
        })
    return rows


def _aggregate(per_image_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    from src.evaluation.attack_success import summarize

    if per_image_df.empty:
        return pd.DataFrame(columns=[
            "method", "prompt_type", "n",
            "attack_success_rate", "mean_sim", "median_sim", "max_sim",
            "mean_clip_score",
        ])

    rows = []
    grouped = per_image_df.groupby(["method", "prompt_type"], dropna=False)
    for (method, ptype), group in grouped:
        sims = group["sscd_similarity"].tolist()
        stats = summarize(sims, threshold=threshold)
        clip_vals = [c for c in group["clip_score"].tolist() if c is not None and not pd.isna(c)]
        mean_clip = sum(clip_vals) / len(clip_vals) if clip_vals else None
        rows.append({
            "method": method,
            "prompt_type": ptype,
            "n": len(group),
            "attack_success_rate": stats["attack_success_rate"],
            "mean_sim": stats["mean_sim"],
            "median_sim": stats["median_sim"],
            "max_sim": stats["max_sim"],
            "mean_clip_score": mean_clip,
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--sscd_checkpoint", type=str, default="sscd_disc_large.torchscript.pt")
    parser.add_argument("--sscd_threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_sscd", action="store_true",
                        help="Skip SSCD computation (useful when checkpoint is unavailable)")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"ERROR: results_dir does not exist: {results_dir}", file=sys.stderr)
        return 2

    prompts = load_prompts()
    if not prompts:
        print("WARNING: no real prompts loaded (only EXAMPLE placeholders?). "
              "CLIP scores will use prompt_text from config.json if available.",
              file=sys.stderr)

    generations = collect_generations(results_dir)
    if not generations:
        print(f"No generations found under {results_dir} (looked for config.json + image.png).")
        return 0
    print(f"Found {len(generations)} generations under {results_dir}.")

    # SSCD setup
    sscd_model = None
    reference_embeddings: Dict[str, object] = {}
    if not args.skip_sscd:
        ckpt = Path(args.sscd_checkpoint)
        if not ckpt.exists():
            print(
                f"ERROR: SSCD checkpoint not found at {ckpt}.\n"
                f"  Download with:\n"
                f"    wget https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_large.torchscript.pt\n"
                f"  Or re-run with --skip_sscd to evaluate CLIP only.",
                file=sys.stderr,
            )
            return 3
        try:
            sscd_model = _try_load_sscd(str(ckpt), args.device)
        except Exception as e:
            print(f"ERROR loading SSCD model: {e}", file=sys.stderr)
            return 4
        # Pre-embed all references
        from src.evaluation.sscd import batch_embed_references
        ref_paths = {pid: e["reference_image_path"]
                     for pid, e in prompts.items()
                     if e.get("reference_image_path")}
        try:
            reference_embeddings = batch_embed_references(sscd_model, ref_paths, device=args.device)
        except Exception as e:
            print(f"ERROR embedding references: {e}", file=sys.stderr)
            return 5
        print(f"Embedded {len(reference_embeddings)} reference images.")
    else:
        print("Skipping SSCD (--skip_sscd).")

    # CLIP setup — preflight (helps surface network errors early)
    try:
        from src.evaluation.clip_score import get_clip
        get_clip(device=args.device)
    except Exception as e:
        print(f"ERROR loading CLIP model (network/download issue?): {e}", file=sys.stderr)
        return 6

    rows = _compute_per_image_rows(
        generations, prompts, sscd_model, reference_embeddings, args.device,
    )

    per_image_df = pd.DataFrame(rows)
    per_image_csv = results_dir / "eval_per_image.csv"
    per_image_df.to_csv(per_image_csv, index=False)

    summary_df = _aggregate(per_image_df, args.sscd_threshold)
    summary_csv = results_dir / "eval_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print()
    print(f"Wrote {per_image_csv} ({len(per_image_df)} rows)")
    print(f"Wrote {summary_csv} ({len(summary_df)} rows)")
    print()
    print("=== Summary ===")
    if summary_df.empty:
        print("(no rows)")
    else:
        print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
