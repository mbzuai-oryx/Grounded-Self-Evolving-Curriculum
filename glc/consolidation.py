"""Exact Block-Diagonal LoRA Direct-Sum Consolidation.

Combines two independently gate-verified PEFT LoRA adapters (e.g., Stage-1 Grounded Bank r1=16 on
self_attn+mlp and Stage-2 Online Joint RL r2=32 on self_attn+mlp+linear_attn+visual.merger) into a
single standard rank-(r1 + r2) PEFT LoRA adapter with zero cross-term (B1 @ A2 or B2 @ A1) interference.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def block_diagonal_lora_tensors(
    stage1_tensors: dict[str, torch.Tensor],
    stage2_tensors: dict[str, torch.Tensor],
    r1: int,
    r2: int,
    w_stage1: float = 0.50,
    w_stage2: float = 0.55,
    w_stage2_exclusive: float = 0.85,
) -> dict[str, torch.Tensor]:
    """Construct exact rank-(r1 + r2) block-diagonal LoRA tensors assuming equal alpha/r scaling.

    For shared modules m in stage1_tensors & stage2_tensors:
      DeltaW(m) = w_stage1 * DeltaW_1(m) + w_stage2 * DeltaW_2(m)
    For Stage-2-exclusive modules m in stage2_tensors - stage1_tensors (e.g. Gated-DeltaNet linear_attn, visual.merger):
      DeltaW(m) = w_stage2_exclusive * DeltaW_2(m)
    """
    extra_s1 = set(stage1_tensors.keys()) - set(stage2_tensors.keys())
    if extra_s1:
        raise ValueError(f"Stage-1 adapter contains keys absent from Stage-2: {sorted(extra_s1)[:5]}")
    if w_stage1 < 0 or w_stage2 < 0 or w_stage2_exclusive < 0:
        raise ValueError("Consolidation weights must be non-negative.")

    s1 = math.sqrt(float(w_stage1))
    s2 = math.sqrt(float(w_stage2))
    s2_excl = math.sqrt(float(w_stage2_exclusive))
    out: dict[str, torch.Tensor] = {}

    for key, v2 in stage2_tensors.items():
        v2f = v2.detach().to(torch.float32).contiguous()
        shared = key in stage1_tensors
        if key.endswith(".lora_A.weight"):
            if v2f.shape[0] != r2:
                raise ValueError(f"Expected rank r2={r2} on {key}, got {tuple(v2f.shape)}")
            if shared:
                v1f = stage1_tensors[key].detach().to(torch.float32)
                if v1f.shape[0] != r1:
                    raise ValueError(f"Expected rank r1={r1} on {key}, got {tuple(v1f.shape)}")
                top = s1 * v1f
                bot = s2 * v2f
            else:
                top = torch.zeros((r1, v2f.shape[1]), dtype=torch.float32)
                bot = s2_excl * v2f
            out[key] = torch.cat([top, bot], dim=0).contiguous()
        elif key.endswith(".lora_B.weight"):
            if v2f.shape[1] != r2:
                raise ValueError(f"Expected rank r2={r2} on {key}, got {tuple(v2f.shape)}")
            if shared:
                v1f = stage1_tensors[key].detach().to(torch.float32)
                if v1f.shape[1] != r1:
                    raise ValueError(f"Expected rank r1={r1} on {key}, got {tuple(v1f.shape)}")
                left = s1 * v1f
                right = s2 * v2f
            else:
                left = torch.zeros((v2f.shape[0], r1), dtype=torch.float32)
                right = s2_excl * v2f
            out[key] = torch.cat([left, right], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected non-LoRA parameter key: {key}")
    return out


def consolidate_peft_adapters(
    stage1_dir: str | Path,
    stage2_dir: str | Path,
    output_dir: str | Path,
    w_stage1: float = 0.50,
    w_stage2: float = 0.55,
    w_stage2_exclusive: float = 0.85,
    verify_tol: float = 1e-5,
) -> Path:
    """Export a verified consolidated PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`)."""
    from safetensors.torch import load_file, save_file

    s1_path = Path(stage1_dir)
    s2_path = Path(stage2_dir)
    out_path = Path(output_dir)

    c1 = json.loads((s1_path / "adapter_config.json").read_text())
    c2 = json.loads((s2_path / "adapter_config.json").read_text())
    r1, a1 = int(c1["r"]), float(c1["lora_alpha"])
    r2, a2 = int(c2["r"]), float(c2["lora_alpha"])
    scale = a2 / r2
    if not math.isclose(a1 / r1, scale, rel_tol=1e-6):
        raise ValueError(f"LoRA alpha/r scaling mismatch: Stage-1 {a1}/{r1} vs Stage-2 {a2}/{r2}")

    t1 = load_file(str(s1_path / "adapter_model.safetensors"))
    t2 = load_file(str(s2_path / "adapter_model.safetensors"))
    comb = block_diagonal_lora_tensors(t1, t2, r1, r2, w_stage1, w_stage2, w_stage2_exclusive)

    # Algebraic equivalence check on sample shared and Stage-2-exclusive layers
    a_keys = sorted(k for k in comb if k.endswith(".lora_A.weight"))
    sample_keys = [k for k in a_keys if k in t1][:2] + [k for k in a_keys if k not in t1][:2]
    for ka in sample_keys:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        dw = scale * (comb[kb] @ comb[ka])
        if ka in t1:
            dw_ref = (
                w_stage1 * scale * (t1[kb].float() @ t1[ka].float())
                + w_stage2 * scale * (t2[kb].float() @ t2[ka].float())
            )
        else:
            dw_ref = w_stage2_exclusive * scale * (t2[kb].float() @ t2[ka].float())
        err = float((dw - dw_ref).abs().max().item())
        if err > verify_tol:
            raise AssertionError(f"Consolidation algebraic error on {ka}: {err} > {verify_tol}")

    out_path.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(c2)
    cfg_out["r"] = r1 + r2
    cfg_out["lora_alpha"] = int(round(scale * (r1 + r2)))
    (out_path / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    save_file(comb, str(out_path / "adapter_model.safetensors"))
    return out_path
