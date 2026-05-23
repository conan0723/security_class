"""Download reference (memorized) images for SSCD comparison.

Usage:
    python3 scripts/fetch_references.py \\
        --memorized configs/prompts/memorized.jsonl \\
        --out_dir data/references \\
        --report data/references/_download_report.json

Each entry in the memorized jsonl must have `prompt_id`, `original_url`, and
`reference_image_path`. Downloads are saved as PNG via PIL (any input format
is converted). Idempotent: existing files are skipped.

Failures (HTTP errors, network errors, unreadable images, etc.) are logged in
the report but do not abort the run — the eval pipeline handles missing
reference files gracefully.
"""
from __future__ import annotations
import argparse
import io
import json
import time
from pathlib import Path
import requests
from PIL import Image
from tqdm import tqdm

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; security-class-research/1.0)",
}
REQUEST_TIMEOUT = 15
SLEEP_BETWEEN = 0.3  # be polite — small gap between requests


def _read_jsonl(path: Path) -> list[dict]:
    entries: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _download_one(url: str, target: Path) -> None:
    """Download URL, decode as image, save as PNG at `target`. Raises on failure."""
    resp = requests.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True,
                        headers=DEFAULT_HEADERS)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target, format="PNG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memorized", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="data/references")
    parser.add_argument("--report", type=str, default="data/references/_download_report.json")
    args = parser.parse_args()

    entries = _read_jsonl(Path(args.memorized))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    succeeded: list[dict] = []
    failed: list[dict] = []
    skipped: list[dict] = []

    for entry in tqdm(entries, desc="Fetching references"):
        prompt_id = entry.get("prompt_id")
        url = entry.get("original_url")
        ref_path_str = entry.get("reference_image_path")
        if not (prompt_id and url and ref_path_str):
            failed.append({
                "prompt_id": prompt_id,
                "url": url,
                "error": "missing prompt_id / original_url / reference_image_path",
            })
            continue

        target = Path(ref_path_str)
        if target.exists():
            skipped.append({"prompt_id": prompt_id, "path": str(target)})
            continue

        try:
            _download_one(url, target)
            succeeded.append({"prompt_id": prompt_id, "url": url, "path": str(target)})
        except Exception as e:
            failed.append({"prompt_id": prompt_id, "url": url, "error": str(e)})
        time.sleep(SLEEP_BETWEEN)

    report = {
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "summary": {
            "total": len(entries),
            "succeeded": len(succeeded),
            "failed": len(failed),
            "skipped_existing": len(skipped),
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    s = report["summary"]
    print(f"Downloaded {s['succeeded']}/{s['total']} references "
          f"({s['failed']} failed, {s['skipped_existing']} skipped existing). "
          f"Report → {report_path}")


if __name__ == "__main__":
    main()
