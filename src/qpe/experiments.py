"""Shared experiment configuration: which phases, precisions and methods we study."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

T_VALUES = [2, 3, 4, 5, 6]
METHODS = ["qpe", "ipe"]
HYBRID_METHODS = ["hqpe2", "hqpe3"]


def exact_phase(t: int) -> float:
    """A phase exactly representable with t bits, bit pattern 1011 0110... so that many
    feed-forward corrections are actually triggered."""
    pattern = "101101"[:t]
    return int(pattern, 2) / 2**t


def phases_for(t: int) -> dict[str, float]:
    return {
        "exact": exact_phase(t),                     # ideal success = 1
        "third": 1 / 3,                               # 0.010101..., never exact
        "halfbin": (int("101101"[:t], 2) + 0.5) / 2**t,  # worst case, success ~ 4/pi^2
    }


# Extension (decoders): "generic" phases drawn once (seed 2026) and kept at least 0.15
# grid steps away from every grid point k/2**t for t = 2..6, so that the histogram fit
# is not hit by the mirror ambiguity next to grid points (see decoders.py).
GENERIC_PHASES = [0.211, 0.3549, 0.6469, 0.7933]


def save(records: list[dict], name: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(records, indent=1, default=str))
    return path


def load(name: str) -> list[dict]:
    return json.loads((RESULTS / f"{name}.json").read_text())
