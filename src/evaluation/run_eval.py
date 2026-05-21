"""Evaluation entry point.

Usage:
    python -m src.evaluation.run_eval --results_dir results/baseline
    python -m src.evaluation.run_eval --results_dir results/intervention/noise_injection

Walks the results directory, loads each (image, config.json) pair, computes
SSCD similarity (against reference memorized image when applicable), CLIP score,
and aggregates an attack success rate. Writes eval_summary.csv to the same dir.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


# TODO: wire up real evaluation once reference image paths in memorized.jsonl are filled in
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--sscd_threshold", type=float, default=0.5)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(results_dir)

    rows = []
    for config_path in results_dir.rglob("config.json"):
        with open(config_path) as f:
            cfg = json.load(f)
        image_path = config_path.parent / "image.png"
        rows.append({
            "prompt_id": cfg["prompt_id"],
            "method": cfg["method"],
            "seed": cfg["seed"],
            "image_path": str(image_path),
            "sscd_similarity": None,     # TODO
            "clip_score": None,           # TODO
        })

    df = pd.DataFrame(rows)
    out_csv = results_dir / "eval_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"Found {len(df)} generations. Wrote skeleton summary to {out_csv}")
    print("NOTE: SSCD / CLIP wiring is TODO — finish reference image paths first.")


if __name__ == "__main__":
    main()
