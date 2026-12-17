"""Modular Public Interface to Grounded Learning Curriculum Task Construction & Overlap Audits.

Wraps `experiments/methods/ours/hard_questions/v3_curriculum.py` and `grounded_curriculum.py` in the
single repository without code duplication.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_HQ_DIR = ROOT / "experiments" / "methods" / "ours" / "hard_questions"
for _p in (str(ROOT), str(_HQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3_curriculum import (  # noqa: E402
    FLOAT_INST,
    LETTER_INST,
    NUMBER_INST,
    PHRASE_INST,
    REALWORLD_LETTER_INST,
    V3_SPECS_FULL,
    V3_SPECS_ZERO_TOOL,
    V4_SPECS_FULL,
    V4_SPECS_ZERO_TOOL,
    YESNO_INST,
    build_oi_v4,
    build_universe,
    generate_v3_item,
)

__all__ = [
    "V3_SPECS_FULL",
    "V3_SPECS_ZERO_TOOL",
    "V4_SPECS_FULL",
    "V4_SPECS_ZERO_TOOL",
    "NUMBER_INST",
    "FLOAT_INST",
    "LETTER_INST",
    "REALWORLD_LETTER_INST",
    "YESNO_INST",
    "PHRASE_INST",
    "generate_v3_item",
    "build_universe",
    "build_oi_v4",
]
