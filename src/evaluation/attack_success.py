"""Attack success rate: fraction of generations where SSCD similarity to the
reference (memorized) image exceeds a threshold."""
from __future__ import annotations
from statistics import mean, median
from typing import Iterable, Dict, Any

DEFAULT_THRESHOLD = 0.5


def attack_success_rate(similarities: Iterable[float],
                        threshold: float = DEFAULT_THRESHOLD) -> float:
    sims = [s for s in similarities if s is not None]
    if not sims:
        return 0.0
    return sum(s >= threshold for s in sims) / len(sims)


def summarize(similarities: Iterable[float],
              threshold: float = DEFAULT_THRESHOLD) -> Dict[str, Any]:
    """Return aggregate stats over SSCD similarities.

    Non-None values are used for stats. If all values are None, stats are None.
    """
    sims = [s for s in similarities if s is not None]
    if not sims:
        return {
            "n": 0,
            "attack_success_rate": None,
            "mean_sim": None,
            "median_sim": None,
            "max_sim": None,
        }
    return {
        "n": len(sims),
        "attack_success_rate": sum(s >= threshold for s in sims) / len(sims),
        "mean_sim": mean(sims),
        "median_sim": median(sims),
        "max_sim": max(sims),
    }
