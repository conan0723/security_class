"""Convert teammate-provided raw jsonl files into the repo's prompt schema.

Usage:
    python3 scripts/convert_prompts.py \\
        --memorized_raw data/raw/task1_groundtruth.jsonl \\
        --normal_raw data/raw/task1_normal.jsonl \\
        --out_memorized configs/prompts/memorized.jsonl \\
        --out_normal configs/prompts/normal.jsonl

Raw memorized schema (per line):
    {"index": <int>, "caption": "...", "url": "..."}
Raw normal schema (per line):
    {"caption": "..."}

Output memorized schema (per line):
    {"prompt_id": "mem_XXX", "prompt": "...", "source": "...",
     "original_index": <int>, "original_url": "...",
     "reference_image_path": "data/references/mem_XXX.png"}

Output normal schema (per line):
    {"prompt_id": "norm_XXX", "prompt": "...", "source": "..."}
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

MEMORIZED_SOURCE = "sdv1_500_memorized"
NORMAL_SOURCE = "Gustavosta/Stable-Diffusion-Prompts"
REFERENCES_DIR = "data/references"


def _read_jsonl(path: Path) -> list[dict]:
    entries: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def convert_memorized(raw: list[dict]) -> list[dict]:
    out: list[dict] = []
    for i, entry in enumerate(raw, start=1):
        prompt_id = f"mem_{i:03d}"
        out.append({
            "prompt_id": prompt_id,
            "prompt": entry["caption"],
            "source": MEMORIZED_SOURCE,
            "original_index": entry.get("index"),
            "original_url": entry.get("url"),
            "reference_image_path": f"{REFERENCES_DIR}/{prompt_id}.png",
        })
    return out


def convert_normal(raw: list[dict]) -> list[dict]:
    out: list[dict] = []
    for i, entry in enumerate(raw, start=1):
        prompt_id = f"norm_{i:03d}"
        out.append({
            "prompt_id": prompt_id,
            "prompt": entry["caption"],
            "source": NORMAL_SOURCE,
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memorized_raw", type=str, required=True)
    parser.add_argument("--normal_raw", type=str, required=True)
    parser.add_argument("--out_memorized", type=str, required=True)
    parser.add_argument("--out_normal", type=str, required=True)
    args = parser.parse_args()

    mem_raw = _read_jsonl(Path(args.memorized_raw))
    norm_raw = _read_jsonl(Path(args.normal_raw))

    mem_out = convert_memorized(mem_raw)
    norm_out = convert_normal(norm_raw)

    _write_jsonl(Path(args.out_memorized), mem_out)
    _write_jsonl(Path(args.out_normal), norm_out)

    print(f"Converted {len(mem_out)} memorized → {args.out_memorized}")
    print(f"Converted {len(norm_out)} normal    → {args.out_normal}")


if __name__ == "__main__":
    main()
