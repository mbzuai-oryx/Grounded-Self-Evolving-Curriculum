"""Programmatic Entrypoints for Grounded Curriculum Training & Evaluation Pipelines.

Delegates directly to the canonical verified trainers and evaluators in `experiments/methods/` so the
repository maintains a single source of truth.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
JOINT_TRAIN_SCRIPT = ROOT / "experiments" / "methods" / "ours" / "hard_questions" / "v3_joint_train.py"
CURRICULUM_SCRIPT = ROOT / "experiments" / "methods" / "ours" / "hard_questions" / "v3_curriculum.py"
EVAL_PEFT_SCRIPT = ROOT / "experiments" / "methods" / "common" / "eval_peft.py"
SCORE_FINAL_SCRIPT = ROOT / "experiments" / "methods" / "common" / "score_final.py"
PAIRED_TEST_SCRIPT = ROOT / "experiments" / "methods" / "common" / "paired_test.py"


def run_script(script: Path, argv: Sequence[str], python_exe: str | None = None) -> int:
    exe = python_exe or sys.executable
    res = subprocess.run([exe, "-u", str(script), *argv], cwd=str(ROOT))
    return int(res.returncode)
