"""Pixel-Disjoint Pre-Registered Held-Out Learnability Probe (`HeldoutProbe`).

Enforces our core scientific gate: no training run or consolidated adapter may be evaluated on external
benchmarks unless it first demonstrates greedy accuracy improvement (`gain >= min_gain`) without
elevated truncation (`cut_increase <= max_cut_increase`) on a frozen, pixel-disjoint training-distribution
probe (`HeldoutProbe`).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_EVOLMM_CODE = ROOT / "experiments" / "methods" / "evolmm" / "code"
for _p in (str(ROOT), str(_EVOLMM_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_heldout_probe_class():
    """Lazy import of `HeldoutProbe` (avoids heavy vision imports during lightweight CLI inspection)."""
    from experiments.methods.ours.learnability.heldout import HeldoutProbe

    return HeldoutProbe


__all__ = ["sha256_file", "load_heldout_probe_class"]
