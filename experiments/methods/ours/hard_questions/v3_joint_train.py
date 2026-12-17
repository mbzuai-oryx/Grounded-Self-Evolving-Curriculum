#!/usr/bin/env python3
"""Grounded Curriculum V3 — 8-GCD Distributed Multi-Domain Proposer-Solver RL Trainer (16 Dec 2026).

Key upgrades over V1/V2:
  1. Full multimodal LoRA targets: adapts Qwen3.5-9B's 24 Gated-DeltaNet linear_attn layers (in_proj_qkv, in_proj_z,
     out_proj) + 8 self_attn layers + all 32 MLP layers + visual.merger (excluding dead mtp.*), and Qwen3-VL-8B's
     36 self_attn/MLP layers + visual.merger + deepstack_merger_list.
  2. Multi-GCD explicit gloo fp32 gradient all-reduce (1 node = 8 MI250X GCDs per seed): 16 proposals and up to 16
     Solver task groups across all 4 domains per step, cosine LR decay (warmup -> peak -> 0.1x), zero DDP wrapper bugs.
  3. True zero_var skip (0 backward passes, 0 KL-erasure steps when p=0 or p=1) + loss_norm='v3' (bounded PG length
     scale in [0.25, 3.0] + pure token-mean KL so verification CoT on yes/no & charts is never KL-penalized by length).
  4. Natural-opener verification exploration (2 of G=8 rollouts on yesno/number/letter/chart_num_text use the model's
     own natural visual opener, replayed from token 0; 0 forced openers on non-numeric short-phrase text).
  5. Truly image-conditioned Proposer over the unscreened high-res zero-COCO V3 universe (real_chart + openimages_scene
     + sci_diagram_geom + visual_verify) with cross-rank domain-matched leave-one-out advantages and equal rollout cap.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, deque
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
import torch
import torch.distributed as dist

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiments/methods/evolmm/code/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import transformers as _tf_init  # noqa: E402,F401
import transformers.processing_utils as _pu  # noqa: E402
_mapping = getattr(_pu, "MODALITY_TO_BASE_CLASS_MAPPING", {})
if _mapping.get("tokenizer") == ("PreTrainedTokenizerBase", "MistralCommonBackend"):
    _mapping["tokenizer"] = ("PreTrainedTokenizerBase", None)
_live_tf = sys.modules["transformers"]
if not hasattr(_live_tf, "AutoModelForVision2Seq"):
    _live_tf.AutoModelForVision2Seq = _live_tf.AutoModelForImageTextToText
_orig_apply_ct = _pu.ProcessorMixin.apply_chat_template
def _v3_no_thinking(self, *args, **kwargs):
    kwargs.setdefault("enable_thinking", False)
    return _orig_apply_ct(self, *args, **kwargs)
_pu.ProcessorMixin.apply_chat_template = _v3_no_thinking

import train  # noqa: E402
import grounded_curriculum as gc_mod  # noqa: E402
import v3_curriculum as v3c  # noqa: E402
from experiments.methods.ours.learnability.heldout import HeldoutProbe  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

_PROC_T0 = time.time()

LLM_TARGET_LEAVES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
}
MERGER_TARGET_LEAVES = {"linear_fc1", "linear_fc2", "0", "2"}


def resolve_v3_lora_targets(base_dir: str | Path) -> tuple[str, ...]:
    """Deterministically resolve all active LLM mixing/MLP modules + visual-to-LLM merger linear layers (no mtp.*)."""
    base_p = Path(base_dir)
    idx_file = base_p / "model.safetensors.index.json"
    if idx_file.is_file():
        weight_keys = list(json.loads(idx_file.read_text())["weight_map"].keys())
    else:
        st_files = sorted(base_p.glob("*.safetensors"))
        weight_keys = []
        for sf in st_files:
            weight_keys.extend(load_file(str(sf)).keys())

    modules = set()
    for wk in weight_keys:
        if not wk.endswith(".weight"):
            continue
        mod = wk[:-len(".weight")]
        if mod.startswith("mtp.") or ".mtp." in mod:
            continue
        leaf = mod.rsplit(".", 1)[-1]
        if ("language_model.layers." in mod or mod.startswith("model.layers.")) and "visual" not in mod:
            if leaf in LLM_TARGET_LEAVES:
                modules.add(mod)
        elif "visual" in mod and "merger" in mod and ".blocks." not in mod and "norm" not in mod and "ln_" not in mod:
            if leaf in MERGER_TARGET_LEAVES:
                modules.add(mod)
    if not modules:
        return train.DEFAULT_LORA_TARGETS
    return tuple(sorted(modules))


def build_v3_domain_prompt(specs_list: list[tuple], domain: str) -> str:
    lines = [
        "You are a visual curriculum proposer inspecting the provided image.",
        f"Propose ONE verifiable visual task specification for the '{domain}' domain in the exact 4-field format:",
        f"{domain} | subtype | difficulty | answer_format",
        "",
        "Allowed specifications for this domain:",
    ]
    for dom, sub, diffs, fmts in specs_list:
        if dom == domain:
            lines.append(f"  - {domain} | {sub} | {'/'.join(diffs)} | {'/'.join(fmts)}")
    lines.extend([
        "",
        "Inspect the image carefully: choose a specification that is actually supported by what is visible in THIS image "
        "(e.g., multi-series vs single-series chart; multi-object depth/spatial/count/sign vs simple scene) and is "
        "challenging yet solvable for the student solver (avoid trivial 'easy' tasks that the student already gets 100% right).",
        "Output ONLY one specification line with 4 pipe-separated fields and nothing else.",
    ])
    return "\n".join(lines)


def parse_v3_spec(text: str, valid_set: set[tuple[str, str, str, str]]):
    raw = (text or "").strip().splitlines()
    if not raw:
        return "malformed", None
    line = raw[0].strip().strip("`\"' ")
    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 4 or not all(parts):
        return "malformed", None
    # Preserve exact case for chart_num_text (lowercase matches all our tokens)
    key = tuple(p.lower() for p in parts)
    if key in valid_set:
        return "valid", key
    return "unsupported", key


def make_domain_canvas(domain: str, ws: list[str]) -> Image.Image:
    """Crisp visual context sheet for programmatic domains so Proposer receives domain-distinct visual conditioning."""
    rng = random.Random(f"canvas:{domain}:20261216")
    if domain == "sci_diagram_geom":
        im, _, _, _ = v3c.generate_programmatic_v3(rng, ws, "sci_diagram_geom", "bottleneck_remove", "hard", "yesno")
        return im
    if domain == "visual_verify":
        im, _, _, _ = v3c.generate_programmatic_v3(rng, ws, "visual_verify", "table_bar_consistency", "hard", "yesno")
        return im
    if domain == "prog_chart":
        im, _, _, _ = v3c.generate_programmatic_v3(rng, ws, "prog_chart", "axis_arith", "hard", "number")
        return im
    img = Image.new("RGB", (512, 384), (244, 246, 250))
    ImageDraw.Draw(img).rectangle([24, 24, 488, 360], outline=(60, 80, 120), width=3)
    return img


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int = 10, min_ratio: float = 0.10) -> float:
    warmup_steps = min(warmup_steps, max(2, total_steps // 10))
    if step <= warmup_steps:
        return max(0.15, float(step) / float(max(1, warmup_steps)))
    if total_steps <= warmup_steps:
        return 1.0
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def sync_and_step_adapter(
    params: list[torch.nn.Parameter],
    opt: torch.optim.Optimizer,
    denom: float,
    max_norm: float,
    use_dist: bool,
) -> float:
    """All-reduce parameter gradients in fp32 over gloo, normalize by denom, clip global norm, and step AdamW."""
    flat_parts = []
    shapes = []
    for p in params:
        shapes.append(p.numel())
        if p.grad is None:
            flat_parts.append(torch.zeros(p.numel(), dtype=torch.float32, device="cpu"))
        else:
            flat_parts.append(p.grad.detach().to(dtype=torch.float32, device="cpu").reshape(-1))
    flat = torch.cat(flat_parts, dim=0)
    if use_dist:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    if not torch.isfinite(flat).all():
        opt.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite synchronized gradient")
    flat.div_(max(float(denom), 1e-6))
    total_norm = float(torch.linalg.vector_norm(flat).item())
    if total_norm > max_norm > 0.0:
        flat.mul_(max_norm / (total_norm + 1e-8))
    offset = 0
    for p, numel in zip(params, shapes):
        chunk = flat[offset:offset + numel].view_as(p).to(device=p.device, dtype=p.dtype)
        p.grad = chunk
        offset += numel
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total_norm


def export_clean_peft_adapter(core: train.VLMCore, adapter_name: str, dst_dir: Path):
    """Export a single named PEFT adapter in clean flat 'base_model.model.<mod>.lora_{A,B}.weight' format."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir, ignore_errors=True)
    tmp_raw = dst_dir.with_name(dst_dir.name + "_raw_tmp")
    if tmp_raw.exists():
        shutil.rmtree(tmp_raw, ignore_errors=True)
    tmp_raw.mkdir(parents=True, exist_ok=True)
    core.model.save_pretrained(str(tmp_raw), selected_adapters=[adapter_name])
    sub_src = tmp_raw if adapter_name == "default" else (tmp_raw / adapter_name)
    raw_sd = load_file(str(sub_src / "adapter_model.safetensors"))
    P = "base_model.model."
    cleaned = {}
    for k, v in raw_sd.items():
        nk = k.replace(f".{adapter_name}.weight", ".weight")
        while nk.startswith(P + P):
            nk = nk[len(P):]
        if not nk.startswith(P):
            nk = P + nk
        cleaned[nk] = v.contiguous()
    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(cleaned, str(dst_dir / "adapter_model.safetensors"))
    acfg = json.loads((sub_src / "adapter_config.json").read_text())
    (dst_dir / "adapter_config.json").write_text(json.dumps(acfg, indent=2) + "\n")
    shutil.rmtree(tmp_raw, ignore_errors=True)
    return len(cleaned)


def run_distributed_probe(
    probe: HeldoutProbe,
    solver: train.VLMRole,
    adapter_name: str | None,
    rank: int,
    world_size: int,
    use_dist: bool,
) -> list[dict]:
    """Evaluate HeldoutProbe items sharded across all ranks, returning exact ordered rows on every rank."""
    my_pairs = []
    for idx in range(rank, len(probe.items), world_size):
        item = probe.items[idx]
        with Image.open(item["image_path"]) as opened:
            rollout, = solver.core.rollouts(
                adapter_name, opened.convert("RGB"), item["question"], 1,
                max_new_tokens=probe.cap, sample=False,
            )
        credit, _ = probe.score(rollout, item["answer_type"], item["answers"][0])
        my_pairs.append((idx, dict(
            qid=item["qid"],
            kind=item["kind"],
            family=item.get("family", item["kind"]),
            correct=credit,
            cut=not rollout.finished,
        )))
    if use_dist:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, my_pairs)
        merged = [pair for sub in gathered for pair in sub]
    else:
        merged = my_pairs
    merged.sort(key=lambda x: x[0])
    assert len(merged) == len(probe.items)
    return [r for _, r in merged]


def parallel_probe_preflight(probe: HeldoutProbe, solver: train.VLMRole, start_step: int,
                             rank: int, world_size: int, use_dist: bool):
    path = probe.run_dir / "learnability_step_00000.json"
    if path.is_file():
        base = probe._read(path)
    else:
        if start_step:
            raise ValueError("Step-0 learnability measurement is missing on resume")
        rows = run_distributed_probe(probe, solver, None, rank, world_size, use_dist)
        target = [r["correct"] for r in rows if r["kind"] == probe.kind]
        headroom = (len(target) - sum(target)) / len(target)
        fam_hr = probe._family_headrooms(rows)
        fam_ok = all(
            hr >= probe.per_family_min_headroom or math.isclose(hr, probe.per_family_min_headroom)
            for hr in fam_hr.values()
        )
        feasible = (headroom >= probe.min_gain or math.isclose(headroom, probe.min_gain)) and fam_ok
        base = dict(rows=rows, headroom=headroom, by_family_headroom=fam_hr, feasible=feasible)
        if rank == 0:
            probe._write(path, base)
        if use_dist:
            dist.barrier()
    if not base["feasible"]:
        raise SystemExit(
            f"[Learnability] {probe.kind} headroom {base['headroom']:.3f} "
            f"(by_family={base.get('by_family_headroom')}) fails feasibility gate"
        )
    probe.baseline = base["rows"]
    if rank == 0:
        print(f"[Learnability] Step 0 {probe.kind} headroom {base['headroom']:.3f} "
              f"by_family={base.get('by_family_headroom')}", flush=True)


def parallel_probe_finish(probe: HeldoutProbe, solver: train.VLMRole,
                          rank: int, world_size: int, use_dist: bool) -> dict:
    checkpoint = probe.run_dir / f"step_{probe.endpoint:05d}"
    if not (checkpoint / "SAVE_OK").is_file():
        raise FileNotFoundError(f"Missing final checkpoint for learnability result: {checkpoint}")
    path = probe.run_dir / f"learnability_step_{probe.endpoint:05d}.json"
    if path.is_file():
        result = probe._read(path)
    else:
        rows = run_distributed_probe(probe, solver, solver.adapter_name, rank, world_size, use_dist)
        pairs = list(zip(rows, probe.baseline, strict=True))
        target = [(a, b) for a, b in pairs if a["kind"] == probe.kind]
        gain = sum(a["correct"] - b["correct"] for a, b in target) / len(target)
        cut_increase = sum(a["cut"] - b["cut"] for a, b in pairs) / len(pairs)
        by_fam = {}
        for a, b in pairs:
            by_fam.setdefault(a.get("family", a["kind"]), []).append(a["correct"] - b["correct"])
        by_fam_gain = {f: round(sum(v) / len(v), 4) for f, v in sorted(by_fam.items())}
        learns = gain >= probe.min_gain or math.isclose(gain, probe.min_gain)
        stable = cut_increase <= probe.max_cut_increase or math.isclose(cut_increase, probe.max_cut_increase)
        result = dict(rows=rows, gain=gain, cut_increase=cut_increase, by_family_gain=by_fam_gain,
                      passed=learns and stable)
        if rank == 0:
            probe._write(path, result)
        if use_dist:
            dist.barrier()
    if rank == 0:
        print(f"[Learnability] {'PASS' if result['passed'] else 'FAIL'} at step {probe.endpoint}: "
              f"{probe.kind} gain {result['gain']:+.4f}, cut_inc {result['cut_increase']:+.4f}, "
              f"by_family={result.get('by_family_gain')}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--universe_dir", type=Path, required=True,
                   help="Directory produced by v3_curriculum.py build (pools/ + probe_full/ + probe_unsup/)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--zero_tool", action="store_true",
                   help="Purely programmatic unsupervised mode (prog_chart + sci_diagram_geom + visual_verify)")
    p.add_argument("--freeze_proposer", action="store_true")
    p.add_argument("--solver_label", choices=["final", "agreement_final"], default="final")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--total_steps", type=int, default=240)
    p.add_argument("--save_every", type=int, default=120)
    p.add_argument("--stop_after_s", type=float, default=0.0)
    p.add_argument("--k_proposals", type=int, default=2)
    p.add_argument("--num_solver_samples", type=int, default=8)
    p.add_argument("--forced_explore", type=int, default=2,
                   help="Number of rollouts seeded with natural inspection opener on yesno/number/letter/chart_num_text")
    p.add_argument("--max_new_tokens_solver", type=int, default=768)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--proposer_lr", type=float, default=4e-5)
    p.add_argument("--proposer_temp", type=float, default=1.15)
    p.add_argument("--kl_coef", type=float, default=0.03)
    p.add_argument("--proposer_kl_coef", type=float, default=0.08)
    p.add_argument("--phrase_max_words", type=int, default=12)
    p.add_argument("--subtype_diversity_penalty", type=float, default=0.30)
    p.add_argument("--dup_penalty", type=float, default=0.35)
    p.add_argument("--curriculum_version", choices=["v3", "v4"], default="v3",
                   help="v3 reproduces Grounded Curriculum V3; v4 enables V4 specs, instruction separation & differentiated credit")
    p.add_argument("--loss_norm", choices=["v3", "dr_grpo", "sum", "mean"], default="v3")
    p.add_argument("--decision_bce", type=float, default=0.0,
                   help="Bounded BCE weight on natural reasoning opener when mode comparison exceeds margin")
    p.add_argument("--reas_gap_bonus", type=float, default=0.0,
                   help="Proposer reward bonus for tasks with positive reasoning-over-direct accuracy gap")
    p.add_argument("--max_eval_per_rank", type=int, default=4,
                   help="Max unique valid proposals instantiated per rank per step")
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help="Online Polyak/EMA decay for Solver LoRA weights (0 disables; e.g. 0.95 in V4)")
    p.add_argument("--ema_start_step", type=int, default=45)
    p.add_argument("--learnability_probe", help="Path to HeldoutProbe spec.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_dist = world_size > 1
    if use_dist and not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method="env://",
            timeout=datetime.timedelta(minutes=45),
        )
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    v4_mode = (a.curriculum_version == "v4")
    if v4_mode:
        specs_list = v3c.V4_SPECS_ZERO_TOOL if a.zero_tool else v3c.V4_SPECS_FULL
    else:
        specs_list = v3c.V3_SPECS_ZERO_TOOL if a.zero_tool else v3c.V3_SPECS_FULL
    valid_set = {(dom, sub, d, f) for dom, sub, diffs, fmts in specs_list for d in diffs for f in fmts}
    domains = sorted({k[0] for k in valid_set})
    domain_prompts = {dom: build_v3_domain_prompt(specs_list, dom) for dom in domains}
    domain_valid_sets = {dom: {k for k in valid_set if k[0] == dom} for dom in domains}

    lora_targets = resolve_v3_lora_targets(a.base)
    if rank == 0:
        print(f"[{a.curriculum_version.upper()}] world_size={world_size} domains={domains} valid_specs={len(valid_set)} "
              f"lora_targets={len(lora_targets)} r={a.lora_r} alpha={a.lora_alpha} loss_norm={a.loss_norm} "
              f"decision_bce={a.decision_bce} ema={a.ema_decay}@{a.ema_start_step}", flush=True)

    run_dir = Path(a.output_dir) / a.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if use_dist:
        dist.barrier()

    # Deterministic resume detection across all ranks
    start_step = 0
    load_solver_dir = None
    load_prop_dir = None
    resume_ckpt_dir = None
    if a.resume and run_dir.is_dir():
        complete = sorted([
            d for d in run_dir.glob("step_*")
            if d.is_dir() and (d / "SAVE_OK").is_file() and (d / "trainer_state.pt").is_file()
        ])
        if complete:
            resume_ckpt_dir = complete[-1]
            start_step = int(resume_ckpt_dir.name.split("_")[1])
            load_solver_dir = str(resume_ckpt_dir / "solver_peft")
            load_prop_dir = str(resume_ckpt_dir)
            if rank == 0:
                print(f"[Resume] Found complete checkpoint {resume_ckpt_dir} at step {start_step}", flush=True)
    else:
        if rank == 0 and any(run_dir.glob("step_*")):
            raise SystemExit(f"[FreshOnly] Existing checkpoints in {run_dir}; pass --resume to continue")
    if use_dist:
        dist.barrier()

    cfg = train.Config(
        solver_model_name=a.base,
        proposer_model_name=a.base,
        output_dir=a.output_dir,
        wandb_run_name=a.run_name,
        wandb_mode="disabled",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        device_map={"": "cuda:0"} if torch.cuda.is_available() else "cpu",
        dtype="bfloat16",
        use_lora_solver=True,
        use_lora_proposer=True,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=0.05,
        lora_target_modules=lora_targets,
        load_solver_adapter=load_solver_dir,
        load_proposer_adapter=load_prop_dir,
        start_step=start_step,
        total_steps=a.total_steps,
        save_every=a.save_every,
        num_solver_samples=a.num_solver_samples,
        max_new_tokens_solver=a.max_new_tokens_solver,
        lr=a.lr,
        kl_coef=a.kl_coef,
        kl_adapt_rate=0.0,
        fix_kl_ref=True,
        group_update=True,
        loss_norm=a.loss_norm,
        decision_bce=a.decision_bce,
        skip_zero_var=True,
        solver_prompt="bank",
        solver_label=a.solver_label,
        phrase_max_words=a.phrase_max_words,
        freeze_proposer=a.freeze_proposer,
        learnability_probe=a.learnability_probe,
        stop_after_s=a.stop_after_s,
        clear_cache_every=8,
        seed=a.seed,
    )
    # Identical initialization seed on every rank so initial LoRA weights match bit-for-bit
    train.set_seed(cfg.seed)
    random.seed(cfg.seed)

    core = train.VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg, apply_lora=True, make_adapters=["proposer"])
    solver = train.VLMRole(core, adapter_name="default")
    proposer = train.VLMRole(core, adapter_name="proposer")
    ref = train.VLMRole(core, adapter_name=None)

    solver_updater = train.PolicyUpdater(solver, ref, cfg, adapter_name="default")
    prop_cfg = train.Config(**{
        **{k: v for k, v in cfg.__dict__.items() if not k.startswith("_")},
        "lr": a.proposer_lr,
        "kl_coef": a.proposer_kl_coef,
        "loss_norm": "mean",
        "decision_bce": 0.0,
        "solver_label": "agreement",  # Proposer generates raw spec text from prompt end
    })
    proposer_updater = train.PolicyUpdater(proposer, ref, prop_cfg, adapter_name="proposer")

    solver_params = list(PolicyUpdater_params(core.model, "default"))
    proposer_params = list(PolicyUpdater_params(core.model, "proposer"))
    assert len(solver_params) == len(lora_targets) * 2, f"Expected {len(lora_targets)*2} solver LoRA tensors, got {len(solver_params)}"

    # Load V3 universe pools
    ws = gc_mod.load_words()
    pools_dir = a.universe_dir / "pools"
    vocab = json.loads((pools_dir / "vocab.json").read_text())
    probe_rgb_blacklist = {
        (( row[0], row[1] ), row[2])
        for row in json.loads((pools_dir / "probe_rgb_blacklist.json").read_text())
    }
    chart_pool = [] if a.zero_tool else json.loads((pools_dir / "real_chart_train.json").read_text())
    oi_pool_file = (pools_dir / "openimages_train_v4.json") if (v4_mode and (pools_dir / "openimages_train_v4.json").is_file()) else (pools_dir / "openimages_train.json")
    oi_pool = [] if a.zero_tool else json.loads(oi_pool_file.read_text())
    oi_rich_pool = [r for r in oi_pool if r.get("depth_pairs") or r.get("spatial_rels") or r.get("multi_counts")] if v4_mode else []
    domain_canvases = {dom: make_domain_canvas(dom, ws) for dom in domains if dom not in ("real_chart", "openimages_scene")}

    recent_specs_by_dom = {dom: deque(maxlen=32) for dom in domains}
    solver_ema: list[torch.Tensor] | None = None
    if resume_ckpt_dir is not None:
        st = torch.load(resume_ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        solver_updater.opt.load_state_dict(st["solver_opt"])
        proposer_updater.opt.load_state_dict(st["proposer_opt"])
        for dom, vals in st.get("recent_specs_by_dom", {}).items():
            if dom in recent_specs_by_dom:
                recent_specs_by_dom[dom].extend(vals)
        if st.get("solver_ema") is not None:
            solver_ema = [t.to(dtype=torch.float32, device="cpu").clone() for t in st["solver_ema"]]

    # Pre-registered HeldoutProbe (pixel-disjoint check against real pools)
    probe = None
    if a.learnability_probe:
        all_real_paths = sorted({r["image_path"] for r in chart_pool} | {r["image_path"] for r in oi_pool})
        probe = HeldoutProbe(
            a.learnability_probe,
            [dict(image_path=p) for p in all_real_paths],
            run_dir,
            cfg.total_steps,
            cfg.max_new_tokens_solver,
            train.score_final_rollout,
        )
        parallel_probe_preflight(probe, solver, cfg.start_step, rank, world_size, use_dist)

    def save_ckpt(step: int, ema_applied: bool = False):
        if rank == 0:
            final_dir = run_dir / f"step_{step:05d}"
            tmp_dir = run_dir / f"step_{step:05d}.tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            n_peft = export_clean_peft_adapter(core, "default", tmp_dir / "solver_peft")
            export_clean_peft_adapter(core, "proposer", tmp_dir / "proposer")
            torch.save({
                "step": step,
                "solver_opt": solver_updater.opt.state_dict(),
                "proposer_opt": proposer_updater.opt.state_dict(),
                "recent_specs_by_dom": {k: list(v) for k, v in recent_specs_by_dom.items()},
                "solver_ema": solver_ema,
                "ema_applied": ema_applied,
            }, tmp_dir / "trainer_state.pt")
            (tmp_dir / "checkpoint_meta.json").write_text(json.dumps({
                "replay_schema": train.REPLAY_SCHEMA,
                "curriculum_version": a.curriculum_version,
                "loss_norm": a.loss_norm,
                "decision_bce": a.decision_bce,
                "ema_decay": a.ema_decay,
                "ema_applied": ema_applied,
                "model_name": core.model_name,
                "lora_r": a.lora_r,
                "lora_alpha": a.lora_alpha,
                "n_solver_peft_tensors": n_peft,
                "step": step,
                "world_size": world_size,
                "time": int(time.time()),
            }, indent=2) + "\n")
            (tmp_dir / "SAVE_OK").write_text("ok\n")
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            os.replace(tmp_dir, final_dir)
            print(f"[Checkpoint] Saved {final_dir.name} (solver_peft tensors={n_peft}, ema_applied={ema_applied})", flush=True)
        if use_dist:
            dist.barrier()

    log_path = run_dir / "iter_log.jsonl"
    if cfg.start_step >= cfg.total_steps and probe is not None:
        parallel_probe_finish(probe, solver, rank, world_size, use_dist)
        if use_dist:
            dist.destroy_process_group()
        return

    for step in range(cfg.start_step + 1, cfg.total_steps + 1):
        step_t0 = time.time()
        lr_mult = cosine_lr_multiplier(step, cfg.total_steps, warmup_steps=15, min_ratio=0.10)
        for g in solver_updater.opt.param_groups:
            g["lr"] = a.lr * lr_mult
        for g in proposer_updater.opt.param_groups:
            g["lr"] = a.proposer_lr * lr_mult

        # Deterministic per-(seed, step, rank) RNG & domain assignment (every step covers all domains across ranks!)
        rank_rng = random.Random(f"{cfg.seed}:v3:step:{step}:rank:{rank}")
        dom = domains[(step - 1 + rank) % len(domains)]
        dom_prompt = domain_prompts[dom]
        dom_valid = domain_valid_sets[dom]

        # Sample actual context image & record for this rank
        scene_rec = None
        if dom == "real_chart":
            scene_rec = rank_rng.choice(chart_pool)
            with Image.open(scene_rec["image_path"]) as im:
                ctx_img = ImageOps.exif_transpose(im).convert("RGB")
        elif dom == "openimages_scene":
            if v4_mode and oi_rich_pool and rank_rng.random() < 0.55:
                scene_rec = rank_rng.choice(oi_rich_pool)
            else:
                scene_rec = rank_rng.choice(oi_pool)
            with Image.open(scene_rec["image_path"]) as im:
                ctx_img = ImageOps.exif_transpose(im).convert("RGB")
        else:
            ctx_img = domain_canvases[dom]

        # 1. Proposer generates K specifications conditioned on the actual image ctx_img
        prop_rollouts = core.rollouts(
            "proposer", ctx_img, dom_prompt, a.k_proposals,
            max_new_tokens=32, temperature=a.proposer_temp, top_p=0.96, sample=True,
        )
        parsed = [parse_v3_spec(r.text, dom_valid) for r in prop_rollouts]
        spec_keys = ["|".join(k) if st == "valid" else "" for st, k in parsed]

        # 2. Verify & roll out Solver on every unique valid proposal on this rank (no oracle cherry-picking!)
        solver_updater.opt.zero_grad(set_to_none=True)
        eval_cache = {}
        local_active_tasks = 0
        local_kl_vals = []
        local_task_records = []

        for p_idx, (status, tup) in enumerate(parsed):
            if status != "valid":
                continue
            key_str = "|".join(tup)
            if key_str in eval_cache:
                continue
            if len(eval_cache) >= a.max_eval_per_rank:
                eval_cache[key_str] = dict(status="deferred", prop_reward=0.0)
                continue
            _, sub, diff, fmt = tup
            item_rng = random.Random(f"{cfg.seed}:v3:step:{step}:rank:{rank}:p:{p_idx}:{key_str}")
            unsup_pen = -0.15 if v4_mode else -0.4

            task_img, q, gold, actual_fmt = None, None, None, fmt
            if dom == "real_chart":
                inst = v3c.instantiate_real_chart(item_rng, scene_rec, sub, diff, fmt, v4_mode=v4_mode)
                if inst is None:
                    eval_cache[key_str] = dict(status="unsupported", prop_reward=unsup_pen)
                    continue
                q, gold, actual_fmt = inst
                task_img = ctx_img
            elif dom == "openimages_scene":
                inst = v3c.instantiate_openimages(item_rng, scene_rec, sub, diff, fmt, vocab, v4_mode=v4_mode)
                if inst is None:
                    eval_cache[key_str] = dict(status="unsupported", prop_reward=unsup_pen)
                    continue
                q, gold, actual_fmt = inst
                task_img = ctx_img
            else:
                for _ in range(5):
                    cand_im, cand_q, cand_ans, _ = v3c.generate_programmatic_v3(item_rng, ws, dom, sub, diff, fmt)
                    # Verify synthetic RGB does not collide with HeldoutProbe V3
                    rgb_b = cand_im.convert("RGB").tobytes()
                    sig_key = (cand_im.size, hashlib.sha256(rgb_b).hexdigest())
                    if sig_key not in probe_rgb_blacklist:
                        task_img, q, gold, actual_fmt = cand_im, cand_q, cand_ans, fmt
                        break
                if task_img is None:
                    eval_cache[key_str] = dict(status="unsupported", prop_reward=unsup_pen)
                    continue

            # Selective natural-opener exploration: 0 forced on PHRASE_INST (ChartQA/A-OKVQA/POPE) & REALWORLD_LETTER_INST
            is_phrase_prompt = q.endswith(v3c.PHRASE_INST)
            is_rw_prompt = q.endswith(v3c.REALWORLD_LETTER_INST)
            if v4_mode:
                is_direct_only = (actual_fmt == "text") or is_phrase_prompt or is_rw_prompt
                n_exp = 0 if is_direct_only else min(a.forced_explore, cfg.num_solver_samples // 2)
            else:
                n_exp = min(a.forced_explore, cfg.num_solver_samples // 2) if actual_fmt != "text" else 0
            n_free = cfg.num_solver_samples - n_exp
            s_rolls = core.rollouts(
                "default", task_img, q, n_free,
                max_new_tokens=cfg.max_new_tokens_solver, temperature=1.0, top_p=0.95, sample=True,
            )
            if n_exp > 0:
                opener = "To find the answer, " if actual_fmt in ("number", "chart_num_text") else "Looking at the image, "
                s_rolls = s_rolls + core.rollouts(
                    "default", task_img, q, n_exp,
                    max_new_tokens=cfg.max_new_tokens_solver, temperature=1.0, top_p=0.95, prefix=opener, sample=True,
                )

            checks = [train.score_final_rollout(r, actual_fmt, gold, phrase_max_words=cfg.phrase_max_words) for r in s_rolls]
            true_acc = sum(c for c, _ in checks) / len(checks)

            if cfg.solver_label == "final":
                s_rewards = []
                for r, (c, _) in zip(s_rolls, checks):
                    rv = float(c)
                    if v4_mode and rv > 0:
                        nw = len(r.text.split())
                        if is_phrase_prompt and cfg.phrase_max_words > 0 and nw > cfg.phrase_max_words:
                            rv = 0.0
                        elif is_rw_prompt and nw > 6:
                            rv = 0.0
                    s_rewards.append(rv)
            else:
                extracted = [train.extract_final_value(r.text, actual_fmt) if r.finished else "" for r in s_rolls]
                non_empty = [v for v in extracted if v]
                maj = train.majority_vote(non_empty)[0] if non_empty else ""
                s_rewards = []
                for r, val in zip(s_rolls, extracted):
                    ok = bool(maj and r.finished and val == maj)
                    nw = len(r.text.split())
                    if ok and actual_fmt == "text" and cfg.phrase_max_words > 0 and nw > cfg.phrase_max_words:
                        ok = False
                    if ok and v4_mode and is_phrase_prompt and cfg.phrase_max_words > 0 and nw > cfg.phrase_max_words:
                        ok = False
                    if ok and v4_mode and is_rw_prompt and nw > 6:
                        ok = False
                    if ok and actual_fmt == "chart_num_text":
                        seg, _ = train._final_tools()
                        seg_s = (seg(r.text) or "").strip()
                        if len(seg_s.split()) > 6 or "%" in seg_s:
                            ok = False
                    s_rewards.append(float(ok))

            p_hat = sum(s_rewards) / len(s_rewards)
            r_var = max(s_rewards) - min(s_rewards)

            # Mode accuracy gap (reasoning rollouts vs free direct rollouts) for bounded decision_bce & Proposer bonus
            rs_r = [rv for idx_r, (rv, (_, is_rs)) in enumerate(zip(s_rewards, checks)) if idx_r >= n_free or is_rs]
            rs_d = [rv for idx_r, (rv, (_, is_rs)) in enumerate(zip(s_rewards, checks)) if idx_r < n_free and not is_rs]
            reas_gap = (sum(rs_r) / len(rs_r) - sum(rs_d) / len(rs_d)) if (rs_r and rs_d) else 0.0
            decision_y = None
            if cfg.decision_bce > 0 and n_exp > 0 and rs_r and rs_d:
                if reas_gap >= 0.12:
                    decision_y = 1.0
                elif reas_gap <= -0.08:
                    decision_y = 0.0

            # Proposer frontier + reasoning-gap reward: strictly 0 when zero_var (p=0 or p=1)
            if r_var < 1e-9:
                prop_r = 0.0
            else:
                prop_r = 4.0 * p_hat * (1.0 - p_hat) * min(1.0, p_hat / 0.375)
                if a.reas_gap_bonus > 0 and reas_gap > 0:
                    prop_r = prop_r + a.reas_gap_bonus * reas_gap
                if a.subtype_diversity_penalty > 0 and len(recent_specs_by_dom[dom]) >= 6:
                    n_subs = max(1, len(dom_valid))
                    thresh = max(0.18, 2.0 / n_subs)
                    sub_share = sum(1 for s in recent_specs_by_dom[dom] if s == key_str) / len(recent_specs_by_dom[dom])
                    if sub_share > thresh:
                        prop_r = prop_r - a.subtype_diversity_penalty * (sub_share / thresh)
                prop_r = max(0.08 if v4_mode else 0.05, prop_r)

            did_upd = False
            if r_var > 1e-9:
                g_mean = sum(s_rewards) / len(s_rewards)
                for g_i, (r_obj, r_val) in enumerate(zip(s_rolls, s_rewards)):
                    dec_t = decision_y if (decision_y is not None and n_exp > 0 and g_i == n_free) else None
                    st_d = solver_updater.step(
                        image=task_img, prompt=q, completion=r_obj,
                        reward=r_val, baseline=g_mean, decision_target=dec_t,
                        group_pos=(g_i, len(s_rolls)),
                        accum_only=True,
                    )
                    local_kl_vals.append(st_d["kl_loss"])
                local_active_tasks += 1
                did_upd = True

            rec_info = dict(
                rank=rank, domain=dom, spec=key_str, subtype=sub, difficulty=diff, fmt=actual_fmt,
                true_acc=round(true_acc, 4), reward_var=round(r_var, 4), prop_reward=round(prop_r, 4),
                reas_gap=round(reas_gap, 4), decision_y=decision_y,
                did_solver_update=did_upd,
                n_cut=sum(not r.finished for r in s_rolls),
                n_reasoned=sum(rs for _, rs in checks),
            )
            eval_cache[key_str] = dict(status="valid", prop_reward=prop_r)
            local_task_records.append(rec_info)

        # Synchronize active task count & step Solver globally (skip completely if global active == 0 -> NO KL erasure!)
        act_tensor = torch.tensor([local_active_tasks], dtype=torch.int64)
        if use_dist:
            dist.all_reduce(act_tensor, op=dist.ReduceOp.SUM)
        global_active_tasks = int(act_tensor.item())
        solver_grad_norm = 0.0
        if global_active_tasks > 0:
            solver_grad_norm = sync_and_step_adapter(
                solver_params, solver_updater.opt,
                denom=max(float(global_active_tasks), 4.0),
                max_norm=cfg.grad_clip,
                use_dist=use_dist,
            )
        else:
            solver_updater.opt.zero_grad(set_to_none=True)

        # Update online Solver LoRA EMA identically across all ranks
        if a.ema_decay > 0.0 and step >= a.ema_start_step:
            if solver_ema is None:
                solver_ema = [p.detach().to(dtype=torch.float32, device="cpu").clone() for p in solver_params]
            else:
                for e_t, p_t in zip(solver_ema, solver_params):
                    e_t.mul_(a.ema_decay).add_(p_t.detach().to(dtype=torch.float32, device="cpu"), alpha=1.0 - a.ema_decay)

        # 3. Gather Proposer rewards across all ranks & compute domain-matched cross-rank LOO advantages
        local_prop_items = []
        for k_i, ((st_i, _), k_str) in enumerate(zip(parsed, spec_keys)):
            if st_i == "malformed":
                r_p = -1.0
                eff_st = "malformed"
            elif st_i == "unsupported":
                r_p = -0.4
                eff_st = "unsupported"
            else:
                ev = eval_cache[k_str]
                r_p = float(ev["prop_reward"])
                eff_st = ev["status"]
            local_prop_items.append(dict(
                rank=rank, idx=k_i, domain=dom, status=eff_st,
                spec=k_str if eff_st == "valid" else "", reward=r_p,
            ))

        if use_dist:
            all_prop_nested = [None] * world_size
            dist.all_gather_object(all_prop_nested, local_prop_items)
            all_prop_items = [x for sub in all_prop_nested for x in sub]
            all_task_nested = [None] * world_size
            dist.all_gather_object(all_task_nested, local_task_records)
            global_tasks = [x for sub in all_task_nested for x in sub]
        else:
            all_prop_items = list(local_prop_items)
            global_tasks = list(local_task_records)

        # Update rolling spec history identically on every rank
        for t_rec in global_tasks:
            recent_specs_by_dom[t_rec["domain"]].append(t_rec["spec"])

        # Domain-matched Leave-One-Out baseline across all non-deferred proposals of the same domain in this step
        by_dom_items = {}
        for item in all_prop_items:
            if item["status"] != "deferred":
                by_dom_items.setdefault(item["domain"], []).append(item)
        local_advs = [0.0] * len(prop_rollouts)
        for d_name, grp in by_dom_items.items():
            spec_counts_dom = Counter(x["spec"] for x in grp if x["spec"])
            tot_r = sum(x["reward"] for x in grp)
            n_g = len(grp)
            for x in grp:
                mean_other = (tot_r - x["reward"]) / max(1, n_g - 1) if n_g > 1 else 0.0
                dup_pen = a.dup_penalty if (x["spec"] and spec_counts_dom[x["spec"]] > 1) else 0.0
                adv = x["reward"] - mean_other - dup_pen
                if x["rank"] == rank:
                    local_advs[x["idx"]] = adv

        prop_grad_norm = None
        if not cfg.freeze_proposer:
            proposer_updater.opt.zero_grad(set_to_none=True)
            for k_i, (r_obj, adv) in enumerate(zip(prop_rollouts, local_advs)):
                proposer_updater.step(
                    image=ctx_img, prompt=dom_prompt, completion=r_obj,
                    reward=adv, baseline=0.0, group_pos=(k_i, len(prop_rollouts)),
                    accum_only=True,
                )
            prop_grad_norm = sync_and_step_adapter(
                proposer_params, proposer_updater.opt,
                denom=float(world_size),
                max_norm=cfg.grad_clip,
                use_dist=use_dist,
            )

        if rank == 0:
            n_valid = sum(x["status"] == "valid" for x in all_prop_items)
            n_unsup = sum(x["status"] == "unsupported" for x in all_prop_items)
            n_malf = sum(x["status"] == "malformed" for x in all_prop_items)
            mean_pr = sum(x["reward"] for x in all_prop_items) / max(1, len(all_prop_items))
            log_rec = dict(
                step=step,
                lr_mult=round(lr_mult, 4),
                dt_s=round(time.time() - step_t0, 2),
                n_proposals=len(all_prop_items),
                valid_frac=round(n_valid / max(1, len(all_prop_items)), 4),
                unsup_frac=round(n_unsup / max(1, len(all_prop_items)), 4),
                malf_frac=round(n_malf / max(1, len(all_prop_items)), 4),
                mean_prop_reward=round(mean_pr, 4),
                global_active_tasks=global_active_tasks,
                solver_grad_norm=round(solver_grad_norm, 4),
                prop_grad_norm=round(prop_grad_norm, 4) if prop_grad_norm is not None else None,
                tasks=global_tasks,
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(log_rec) + "\n")
            if step <= 5 or step % 5 == 0:
                acc_mean = (sum(t["true_acc"] for t in global_tasks) / len(global_tasks)) if global_tasks else 0.0
                print(
                    f"[Step {step:03d}/{cfg.total_steps}] dt={log_rec['dt_s']:.1f}s valid={log_rec['valid_frac']:.2f} "
                    f"unsup={log_rec['unsup_frac']:.2f} active={global_active_tasks}/{len(global_tasks)} "
                    f"acc={acc_mean:.3f} p_r={mean_pr:+.3f} s_gnorm={solver_grad_norm:.3f}",
                    flush=True,
                )

        if cfg.clear_cache_every > 0 and step % cfg.clear_cache_every == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if step == cfg.total_steps and solver_ema is not None:
            with torch.no_grad():
                for p_t, e_t in zip(solver_params, solver_ema):
                    p_t.copy_(e_t.to(device=p_t.device, dtype=p_t.dtype))
            save_ckpt(step, ema_applied=True)
        elif (cfg.save_every and step % cfg.save_every == 0) or step == cfg.total_steps:
            save_ckpt(step, ema_applied=False)

        # Synchronized walltime stop check across all ranks
        should_stop = int(bool(cfg.stop_after_s and step < cfg.total_steps and (time.time() - _PROC_T0) > cfg.stop_after_s))
        if use_dist:
            stop_t = torch.tensor([should_stop], dtype=torch.int64)
            dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
            should_stop = int(stop_t.item())
        if should_stop:
            if not (cfg.save_every and step % cfg.save_every == 0):
                save_ckpt(step)
            if rank == 0:
                print(f"[StopAfter] Cleanly saved step {step} for resume", flush=True)
            break
    else:
        if probe is not None:
            parallel_probe_finish(probe, solver, rank, world_size, use_dist)

    if use_dist:
        dist.barrier()
        dist.destroy_process_group()


def PolicyUpdater_params(model: torch.nn.Module, adapter_name: str) -> list[torch.nn.Parameter]:
    return [
        p for n, p in sorted(model.named_parameters())
        if p.requires_grad and f".{adapter_name}." in n
    ]


if __name__ == "__main__":
    main()
