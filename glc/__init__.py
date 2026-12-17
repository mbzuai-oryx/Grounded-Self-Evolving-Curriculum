"""Grounded Learning Curriculum (GLC) for Self-Evolving Large Multimodal Models.

Provides a clean, modular interface for:
  - Standalone inference with released Solver PEFT adapters (`GroundedVLM`, `extract_final_segment`)
  - Exact rank-(r1 + r2) block-diagonal LoRA consolidation (`block_diagonal_lora_tensors`, `consolidate_peft_adapters`)
  - Grounded visual task specifications and pixel-disjoint learnability probes (`HeldoutProbe`)
  - Unified CLI (`python -m glc` / `glc`) for universe construction, Proposer-Solver RL, consolidation, and evaluation.
"""
from __future__ import annotations

__version__ = "1.0.0"

from glc.consolidation import block_diagonal_lora_tensors, consolidate_peft_adapters
from glc.inference import GroundedVLM, extract_final_segment

__all__ = [
    "__version__",
    "GroundedVLM",
    "extract_final_segment",
    "block_diagonal_lora_tensors",
    "consolidate_peft_adapters",
]
