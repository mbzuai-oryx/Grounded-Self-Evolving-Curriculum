#!/usr/bin/env python3
"""Joint Grounded Proposer-Solver RL trainer (2 Dec 2026).

Single shared VLM backbone (Qwen3.5-9B or Qwen3-VL-8B) with two LoRA adapters:
  - 'proposer': writes K structured task specifications from the image + grammar
  - 'default' : Solver trained via multimodal+EOS Dr. GRPO on program-verified targets

Reuses the qualified VLMCore, VLMRole, PolicyUpdater, score_final_rollout, and HeldoutProbe
from experiments/methods/evolmm/code/src/train.py. Supports exact matched controls:
  - Learned Proposer + Verified Evidence (default)
  - Frozen Proposer  + Verified Evidence (--freeze_proposer)
  - Learned Proposer + Majority-Vote Agreement (--solver_label agreement_final)
  - Purely unsupervised (zero frozen tools, --no_photo) vs Full grounded (+ dual-detector COCO photos)
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, deque
from pathlib import Path

from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiments/methods/evolmm/code/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train  # noqa: E402
import grounded_curriculum as gc_mod  # noqa: E402
from experiments.methods.ours.learnability.heldout import HeldoutProbe  # noqa: E402

_PROC_T0 = time.time()


def build_proposer_grammar_prompt(allowed_specs, include_photo: bool, target_family: str | None = None,
                                  include_v2_photo: bool = False, include_v22: bool = False):
    lines = [
        "You are a visual reasoning curriculum proposer.",
        (f"Propose ONE verifiable visual reasoning task specification for the '{target_family}' family in the exact format:"
         if target_family else
         "Propose ONE verifiable visual reasoning task specification in the exact format:"),
        "family | subtype | difficulty | answer_format",
        "",
        "Allowed specifications (choose one exact valid combination):",
    ]
    by_fam = {}
    for fam, sub, diffs, fmts in allowed_specs:
        if target_family and fam != target_family:
            continue
        by_fam.setdefault(fam, []).append(f"  - {fam} | {sub} | {'/'.join(diffs)} | {'/'.join(fmts)}")
    for fam in sorted(by_fam):
        lines.extend(by_fam[fam])
    if include_v22:
        if target_family is None or target_family == "real_chart":
            lines.append("  - real_chart | chart_arith | medium/hard | number")
            lines.append("  - real_chart | chart_compare | medium/hard | yesno")
            lines.append("  - real_chart | chart_second | medium/hard | text")
        if target_family is None or target_family == "photo_scene":
            lines.append("  - photo_scene | photo_exists | medium/hard | yesno")
            lines.append("  - photo_scene | photo_count_verify | hard | yesno")
            lines.append("  - photo_scene | photo_depth_verify | hard | yesno")
            lines.append("  - photo_scene | photo_depth | medium/hard | letter")
            lines.append("  - photo_scene | photo_count | medium/hard | number/letter")
    elif include_v2_photo:
        if target_family is None or target_family == "photo_scene":
            lines.append("  - photo_scene | photo_hard_neg | medium/hard | yesno")
            lines.append("  - photo_scene | photo_depth | medium/hard | letter")
            lines.append("  - photo_scene | photo_count | medium/hard | number/letter")
        if target_family is None or target_family == "photo_ocr":
            lines.append("  - photo_ocr | ocr_grounded | medium/hard | text")
    elif include_photo and (target_family is None or target_family == "photo_grounded"):
        lines.append("  - photo_grounded | photo_count | hard | number/letter")
        lines.append("  - photo_grounded | photo_exists | hard | yesno")
    lines.extend([
        "",
        "Choose a task that is challenging yet solvable for the current solver. Vary subtypes and formats.",
    ])
    if target_family is None:
        lines.extend([
            "Examples of valid single-line outputs:",
            "  multi_chart | axis_arith | hard | letter",
            "  geom_visual | composite_area | medium | number",
            "  diagram_flow | hop_reach | hard | letter",
            "  visual_grid | spatial_conj_count | hard | number",
        ])
    lines.append("Output ONLY one specification line with 4 pipe-separated fields and nothing else.")
    return "\n".join(lines)


def parse_spec_line(text: str, valid_set: set[tuple[str, str, str, str]]):
    """Returns ('valid', tuple), ('unsupported', tuple), or ('malformed', None)."""
    raw = (text or "").strip().splitlines()
    if not raw:
        return "malformed", None
    line = raw[0].strip().strip("`\"' ")
    parts = [p.strip().lower() for p in line.split("|")]
    if len(parts) != 4 or not all(parts):
        return "malformed", None
    key = tuple(parts)
    if key in valid_set:
        return "valid", key
    return "unsupported", key


def compute_loo_advantages(rewards: list[float], keys: list[str], dup_penalty: float = 0.25) -> list[float]:
    """Unbiased leave-one-out baseline with exact marginal duplicate cost (method.tex Eq. 3)."""
    k = len(rewards)
    if k <= 1:
        return [0.0] * k
    counts = Counter(keys)
    total = sum(rewards)
    advs = []
    for i in range(k):
        mean_other = (total - rewards[i]) / (k - 1)
        dup = dup_penalty if (keys[i] and counts[keys[i]] > 1) else 0.0
        advs.append(rewards[i] - mean_other - dup)
    return advs


class PhotoTaskPool:
    """Optional pool of dual-detector verified COCO photo tasks (split=='train' only)."""
    def __init__(self, hard_bank_path: Path, seed: int):
        rows = [r for r in json.loads(hard_bank_path.read_text()) if r.get("split") == "train"]
        self.count_rows = [r for r in rows if r.get("family") == "count"]
        self.yes_rows = [r for r in rows if r.get("family") == "yes"]
        self.no_rows = [r for r in rows if str(r.get("family", "")).startswith("no")]
        self.all_photo_paths = sorted({r["image_path"] for r in rows})
        self.rng = random.Random(seed)

    def sample_context_image(self, rng: random.Random) -> tuple[Image.Image, str]:
        p = rng.choice(self.all_photo_paths)
        with Image.open(p) as im:
            return im.convert("RGB"), p

    def instantiate(self, rng: random.Random, subtype: str, fmt: str):
        if subtype == "photo_count" and self.count_rows:
            r = rng.choice(self.count_rows)
            ans = r["answers"][0]
            with Image.open(r["image_path"]) as im:
                img = im.convert("RGB")
            if fmt == "letter":
                q, L = gc_mod._mc(rng, r["question"], ans, gc_mod._int_distractors(rng, int(ans), lo=0))
                return img, q, L, r["image_path"]
            return img, r["question"] + "\n" + gc_mod.NUMBER_INST, str(ans), r["image_path"]
        if subtype == "photo_exists" and self.yes_rows and self.no_rows:
            r = rng.choice(self.yes_rows if rng.random() < 0.5 else self.no_rows)
            with Image.open(r["image_path"]) as im:
                img = im.convert("RGB")
            return img, r["question"] + "\n" + gc_mod.PHRASE_INST, r["answers"][0], r["image_path"]
        return None


class V2BankPhotoPool:
    """Real-photo pool backed by screened unified_v2 bank (photo_hard_neg, photo_depth, photo_count, ocr_grounded)."""
    REAL_FAMILIES = ("photo_hard_neg", "photo_depth", "photo_count", "ocr_grounded")

    def __init__(self, bank_path: Path, seed: int):
        rows = [r for r in json.loads(bank_path.read_text()) if r.get("family") in self.REAL_FAMILIES]
        self.by_key: dict[tuple[str, str, str], list[dict]] = {}
        self.by_sub: dict[str, list[dict]] = {}
        for r in rows:
            sub = r["family"]
            fmt = r["answer_type"]
            p_img = float((r.get("screen") or {}).get("p_img", 0.5))
            diff = "hard" if p_img < 0.5 else "medium"
            self.by_key.setdefault((sub, diff, fmt), []).append(r)
            self.by_sub.setdefault(sub, []).append(r)
        self.all_photo_paths = sorted({r["image_path"] for r in rows})
        self.rng = random.Random(seed)

    def instantiate(self, rng: random.Random, subtype: str, diff: str, fmt: str):
        pool = self.by_key.get((subtype, diff, fmt))
        if not pool:
            pool = [r for r in self.by_sub.get(subtype, []) if r.get("answer_type") == fmt]
        if not pool:
            pool = self.by_sub.get(subtype, [])
        if not pool:
            return None
        if subtype == "photo_hard_neg":
            yes_rows = [r for r in pool if str(r["answers"][0]).lower() == "yes"]
            no_rows = [r for r in pool if str(r["answers"][0]).lower() == "no"]
            if yes_rows and no_rows:
                r = rng.choice(yes_rows if rng.random() < 0.5 else no_rows)
            else:
                r = rng.choice(pool)
        else:
            r = rng.choice(pool)
        with Image.open(r["image_path"]) as im:
            img = im.convert("RGB")
        return img, r["question"], str(r["answers"][0]), r["image_path"]


class V22BankPool:
    """OCR-free real-chart + real-photo counterfactual pool backed by bank_v22_clean.json."""
    REAL_SUBS = (
        "chart_arith", "chart_compare", "chart_second",
        "photo_exists", "photo_count_verify", "photo_depth_verify", "photo_hard_neg",
        "photo_depth", "photo_count",
    )

    def __init__(self, bank_path: Path, seed: int):
        raw = json.loads(bank_path.read_text())
        self.by_sub: dict[str, list[dict]] = {}
        for r in raw:
            sub = r.get("family") or r.get("kind") or ""
            if sub == "photo_hard_neg":
                sub = "photo_exists"
            if sub in self.REAL_SUBS:
                self.by_sub.setdefault(sub, []).append(r)
        self.all_photo_paths = sorted({r["image_path"] for rows in self.by_sub.values() for r in rows})
        self.rng = random.Random(seed)

    def instantiate(self, rng: random.Random, subtype: str, diff: str, fmt: str):
        pool = [r for r in self.by_sub.get(subtype, []) if r.get("answer_type") == fmt]
        if not pool:
            pool = self.by_sub.get(subtype, [])
        if not pool:
            return None
        if fmt == "yesno":
            ys = [r for r in pool if str(r["answers"][0]).lower() == "yes"]
            ns = [r for r in pool if str(r["answers"][0]).lower() == "no"]
            r = rng.choice(ys if (ys and ns and rng.random() < 0.5) else (ns if ns else pool))
        else:
            r = rng.choice(pool)
        ans = str(r["answers"][0])
        with Image.open(r["image_path"]) as im:
            img = im.convert("RGB")
        if subtype == "photo_count" and fmt == "letter" and r.get("answer_type") == "number":
            q_stem = r["question"].splitlines()[0]
            q, L = gc_mod._mc(rng, q_stem, ans, gc_mod._int_distractors(rng, int(ans), lo=0))
            return img, q, L, r["image_path"]
        return img, r["question"], ans, r["image_path"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--specs_file", help="Optional JSON list of allowed [fam, sub, [diffs], [fmts]] (default: all SPECS)")
    p.add_argument("--include_photo", action="store_true")
    p.add_argument("--v2_bank", help="Optional screened V2 bank JSON supplying photo_scene & photo_ocr real-image pools")
    p.add_argument("--v22_bank", help="Optional OCR-free V2.2 bank JSON supplying real_chart & photo_scene pools")
    p.add_argument("--hard_bank", default=str(gc_mod.HARD_BANK_PATH))
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--learnability_probe", help="JSON spec for HeldoutProbe at step 0 and final step")
    p.add_argument("--freeze_proposer", action="store_true")
    p.add_argument("--solver_label", choices=["final", "agreement_final"], default="final")
    p.add_argument("--total_steps", type=int, default=600)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--stop_after_s", type=float, default=0.0)
    p.add_argument("--k_proposals", type=int, default=4)
    p.add_argument("--num_solver_samples", type=int, default=8)
    p.add_argument("--max_solver_tasks_per_step", type=int, default=2)
    p.add_argument("--max_new_tokens_solver", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--proposer_lr", type=float, default=3e-5)
    p.add_argument("--proposer_temp", type=float, default=1.2)
    p.add_argument("--kl_coef", type=float, default=0.04)
    p.add_argument("--proposer_kl_coef", type=float, default=None,
                   help="Optional separate KL coef for Proposer (defaults to --kl_coef)")
    p.add_argument("--phrase_max_words", type=int, default=12)
    p.add_argument("--diversity_window", type=int, default=16)
    p.add_argument("--diversity_penalty", type=float, default=0.25)
    p.add_argument("--subtype_diversity_penalty", type=float, default=0.0,
                   help="Rolling within-domain subtype anti-collapse penalty (0 = disabled)")
    p.add_argument("--dup_penalty", type=float, default=0.25,
                   help="Within-batch duplicate proposal penalty in LOO advantages")
    p.add_argument("--stratify_domains", action="store_true",
                   help="Cycle target family each step so every visual domain gets balanced coverage while Proposer learns subtype/difficulty/format")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    allowed_specs = json.loads(Path(a.specs_file).read_text()) if a.specs_file else gc_mod.SPECS
    valid_set = set()
    for fam, sub, diffs, fmts in allowed_specs:
        for d in diffs:
            for f in fmts:
                valid_set.add((fam, sub, d, f))
    include_v22 = bool(a.v22_bank)
    include_v2 = bool(a.v2_bank) and not include_v22
    if include_v22:
        for d in ("medium", "hard"):
            valid_set.add(("real_chart", "chart_arith", d, "number"))
            valid_set.add(("real_chart", "chart_compare", d, "yesno"))
            valid_set.add(("real_chart", "chart_second", d, "text"))
            valid_set.add(("photo_scene", "photo_exists", d, "yesno"))
            valid_set.add(("photo_scene", "photo_depth", d, "letter"))
            valid_set.add(("photo_scene", "photo_count", d, "number"))
            valid_set.add(("photo_scene", "photo_count", d, "letter"))
        valid_set.add(("photo_scene", "photo_count_verify", "hard", "yesno"))
        valid_set.add(("photo_scene", "photo_depth_verify", "hard", "yesno"))
    elif include_v2:
        for d in ("medium", "hard"):
            valid_set.add(("photo_scene", "photo_hard_neg", d, "yesno"))
            valid_set.add(("photo_scene", "photo_depth", d, "letter"))
            valid_set.add(("photo_scene", "photo_count", d, "number"))
            valid_set.add(("photo_scene", "photo_count", d, "letter"))
            valid_set.add(("photo_ocr", "ocr_grounded", d, "text"))
    elif a.include_photo:
        valid_set.add(("photo_grounded", "photo_count", "hard", "number"))
        valid_set.add(("photo_grounded", "photo_count", "hard", "letter"))
        valid_set.add(("photo_grounded", "photo_exists", "hard", "yesno"))

    proposer_prompt = build_proposer_grammar_prompt(allowed_specs, a.include_photo, include_v2_photo=include_v2, include_v22=include_v22)
    domains = sorted({k[0] for k in valid_set})
    domain_prompts = {fam: build_proposer_grammar_prompt(allowed_specs, a.include_photo, target_family=fam,
                                                         include_v2_photo=include_v2, include_v22=include_v22) for fam in domains}
    domain_valid_sets = {fam: {k for k in valid_set if k[0] == fam} for fam in domains}
    n_families = len(domains)

    cfg = train.Config(
        solver_model_name=a.base,
        proposer_model_name=a.base,
        output_dir=a.output_dir,
        wandb_run_name=a.run_name,
        wandb_mode="disabled",
        device="cuda",
        device_map="auto",
        dtype="bfloat16",
        use_lora_solver=True,
        use_lora_proposer=True,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=0.05,
        total_steps=a.total_steps,
        save_every=a.save_every,
        max_checkpoints=100,
        keep_all_checkpoints=True,
        fresh_only=not a.resume,
        num_solver_samples=a.num_solver_samples,
        max_new_tokens_solver=a.max_new_tokens_solver,
        lr=a.lr,
        kl_coef=a.kl_coef,
        kl_adapt_rate=0.0,
        fix_kl_ref=True,
        group_update=True,
        loss_norm="sum",
        loss_norm_const=64.0,
        skip_zero_var=True,
        solver_prompt="bank",
        solver_label=a.solver_label,
        phrase_max_words=a.phrase_max_words,
        freeze_proposer=a.freeze_proposer,
        learnability_probe=a.learnability_probe,
        stop_after_s=a.stop_after_s,
        clear_cache_every=10,
        seed=a.seed,
    )
    cfg = train.maybe_autoresume(cfg)
    train.set_seed(cfg.seed)
    random.seed(cfg.seed)

    core = train.VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg, apply_lora=True, make_adapters=["proposer"])
    solver = train.VLMRole(core, adapter_name="default")
    proposer = train.VLMRole(core, adapter_name="proposer")
    ref = train.VLMRole(core, adapter_name=None)

    solver_updater = train.PolicyUpdater(solver, ref, cfg, adapter_name="default")
    prop_kl_coef = a.proposer_kl_coef if a.proposer_kl_coef is not None else cfg.kl_coef
    prop_cfg = train.Config(**{**{k: v for k, v in cfg.__dict__.items() if not k.startswith("_")},
                               "lr": a.proposer_lr, "kl_coef": prop_kl_coef, "loss_norm": "mean"})
    proposer_updater = train.PolicyUpdater(proposer, ref, prop_cfg, adapter_name="proposer")

    run_dir = Path(cfg.output_dir) / cfg.wandb_run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ws = gc_mod.load_words()
    v22_pool = V22BankPool(Path(a.v22_bank), a.seed) if include_v22 else None
    v2_photo_pool = V2BankPhotoPool(Path(a.v2_bank), a.seed) if include_v2 else None
    photo_pool = PhotoTaskPool(Path(a.hard_bank), a.seed) if (a.include_photo and not include_v2 and not include_v22) else None
    neutral_img = Image.new("RGB", (256, 256), (245, 245, 245))
    recent_fams = deque(maxlen=max(1, a.diversity_window))
    recent_specs_by_fam = {fam: deque(maxlen=24) for fam in domains}

    # Restore state on resume
    resume_dir = getattr(cfg, "_resume_dir", None)
    if resume_dir and os.path.isdir(resume_dir):
        st = torch.load(os.path.join(resume_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
        solver_updater.opt.load_state_dict(st["solver_opt"])
        proposer_updater.opt.load_state_dict(st["proposer_opt"])
        random.setstate(st["py_random_state"])
        torch.set_rng_state(st["torch_rng_state"])
        recent_fams.extend(st.get("recent_fams", []))
        print(f"[Resume] Restored joint state from {resume_dir} at step {cfg.start_step}", flush=True)

    # Optional HeldoutProbe (pixel-disjoint check against photo pool if used)
    probe = None
    if a.learnability_probe:
        all_paths = (v22_pool.all_photo_paths if v22_pool else
                     (v2_photo_pool.all_photo_paths if v2_photo_pool else
                      (photo_pool.all_photo_paths if photo_pool else [])))
        train_items = [dict(image_path=p) for p in all_paths]
        probe = HeldoutProbe(a.learnability_probe, train_items, run_dir, cfg.total_steps,
                             cfg.max_new_tokens_solver, train.score_final_rollout)
        probe.preflight(solver, cfg.start_step)

    def save_ckpt(step: int):
        final_dir = run_dir / f"step_{step:05d}"
        tmp_dir = run_dir / f"step_{step:05d}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        sub = tmp_dir / "solver"
        sub.mkdir(parents=True, exist_ok=True)
        core.model.save_pretrained(str(sub), save_adapter=True)
        if core.tokenizer is not None:
            core.tokenizer.save_pretrained(str(sub))
        if core.processor is not None:
            core.processor.save_pretrained(str(sub))
        (sub / "checkpoint_meta.json").write_text(json.dumps({
            "replay_schema": train.REPLAY_SCHEMA,
            "model_name": core.model_name,
            "is_lora": True,
            "adapter_names": getattr(core, "adapter_names", []),
            "step": step,
            "time": int(time.time()),
        }, indent=2))
        torch.save({
            "step": step,
            "solver_opt": solver_updater.opt.state_dict(),
            "proposer_opt": proposer_updater.opt.state_dict(),
            "py_random_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "recent_fams": list(recent_fams),
        }, tmp_dir / "trainer_state.pt")
        (tmp_dir / "SAVE_OK").write_text("ok\n")
        os.replace(tmp_dir, final_dir)
        print(f"[Checkpoint] Saved {final_dir.name}", flush=True)

    log_path = run_dir / "iter_log.jsonl"
    print(f"[Joint] Starting {cfg.wandb_run_name} steps {cfg.start_step+1}..{cfg.total_steps} "
          f"freeze_proposer={cfg.freeze_proposer} label={cfg.solver_label} valid_specs={len(valid_set)}", flush=True)

    for step in range(cfg.start_step + 1, cfg.total_steps + 1):
        step_rng = random.Random(f"{cfg.seed}:step:{step}")
        # Neutral canvas avoids biasing the Proposer exclusively toward photo_grounded at step 0;
        # real COCO photos are still sampled whenever photo_grounded is proposed.
        ctx_img = neutral_img

        # 1. Proposer writes K candidate specs (stratified by domain if --stratify_domains)
        if a.stratify_domains:
            step_domain = domains[(step - 1) % len(domains)]
            step_prompt = domain_prompts[step_domain]
            step_valid_set = domain_valid_sets[step_domain]
        else:
            step_prompt = proposer_prompt
            step_valid_set = valid_set
        prop_rollouts = core.rollouts(
            "proposer", ctx_img, step_prompt, a.k_proposals,
            max_new_tokens=28, temperature=a.proposer_temp, top_p=0.98, sample=True,
        )
        parsed = [parse_spec_line(r.text, step_valid_set) for r in prop_rollouts]
        spec_keys = ["|".join(k) if st == "valid" else "" for st, k in parsed]

        # 2. Roll out Solver on each unique valid spec so every candidate gets its exact 4p(1-p) reward,
        #    then prioritize the highest-learnability active-variance tasks for Solver updates.
        eval_cache = {}
        pending_updates = []
        step_records = []
        for idx, (status, tup) in enumerate(parsed):
            if status != "valid":
                continue
            key_str = "|".join(tup)
            if key_str in eval_cache:
                continue
            fam, sub, diff, fmt = tup
            item_rng = random.Random(f"{cfg.seed}:step:{step}:item:{idx}:{key_str}")
            if fam in ("real_chart", "photo_scene") and v22_pool is not None:
                inst = v22_pool.instantiate(item_rng, sub, diff, fmt)
                if inst is None:
                    eval_cache[key_str] = dict(status="unsupported", reward=-0.5)
                    continue
                task_img, q, gold, _ = inst
            elif fam in ("photo_scene", "photo_ocr") and v2_photo_pool is not None:
                inst = v2_photo_pool.instantiate(item_rng, sub, diff, fmt)
                if inst is None:
                    eval_cache[key_str] = dict(status="unsupported", reward=-0.5)
                    continue
                task_img, q, gold, _ = inst
            elif fam == "photo_grounded":
                inst = photo_pool.instantiate(item_rng, sub, fmt)
                if inst is None:
                    eval_cache[key_str] = dict(status="unsupported", reward=-0.5)
                    continue
                task_img, q, gold, _ = inst
            else:
                task_img, q, gold, _ = gc_mod.generate_item(item_rng, ws, fam, sub, diff, fmt)

            s_rolls = core.rollouts(
                "default", task_img, q, cfg.num_solver_samples,
                max_new_tokens=cfg.max_new_tokens_solver, temperature=1.0, top_p=1.0, sample=True,
            )
            checks = [train.score_final_rollout(r, fmt, gold, phrase_max_words=cfg.phrase_max_words) for r in s_rolls]
            true_acc = sum(c for c, _ in checks) / len(checks)
            p_hat = true_acc
            prop_r = 4.0 * p_hat * (1.0 - p_hat)
            # Mild anti-collapse diversity penalty if one family exceeds 1.5x uniform share in rolling window
            if len(recent_fams) >= max(4, n_families) and a.diversity_penalty > 0:
                share = sum(1 for f in recent_fams if f == fam) / len(recent_fams)
                if share > 1.5 / n_families:
                    prop_r = max(0.0, prop_r - a.diversity_penalty)
            # Within-domain subtype anti-collapse penalty (prevents collapsing onto 1 spec inside a domain)
            if a.subtype_diversity_penalty > 0 and fam in recent_specs_by_fam and len(recent_specs_by_fam[fam]) >= 4:
                n_subs = max(1, len(domain_valid_sets[fam]))
                thresh = max(0.20, 2.0 / n_subs)
                sub_share = sum(1 for s in recent_specs_by_fam[fam] if s == key_str) / len(recent_specs_by_fam[fam])
                if sub_share > thresh:
                    prop_r = max(0.0, prop_r - a.subtype_diversity_penalty * (sub_share / thresh))

            if cfg.solver_label == "final":
                s_rewards = [c for c, _ in checks]
            else:
                extracted = [train.extract_final_value(r.text, fmt) if r.finished else "" for r in s_rolls]
                non_empty = [v for v in extracted if v]
                maj = train.majority_vote(non_empty)[0] if non_empty else ""
                s_rewards = []
                for r, val in zip(s_rolls, extracted):
                    ok = bool(maj and r.finished and val == maj)
                    if ok and fmt == "text" and cfg.phrase_max_words > 0 and len(r.text.split()) > cfg.phrase_max_words:
                        ok = False
                    s_rewards.append(float(ok))

            r_var = max(s_rewards) - min(s_rewards)
            info = dict(
                spec=key_str, family=fam, subtype=sub, difficulty=diff, fmt=fmt,
                true_acc=round(true_acc, 4), prop_reward=round(prop_r, 4),
                reward_var=round(r_var, 4),
                did_solver_update=False, solver_kl=None, solver_grad=None,
                n_cut=sum(not r.finished for r in s_rolls),
                n_reasoned=sum(rs for _, rs in checks),
            )
            eval_cache[key_str] = info
            step_records.append(info)
            pending_updates.append((r_var > 1e-9, prop_r, info, task_img, q, s_rolls, s_rewards))

        # Apply Solver updates to active-variance tasks first (up to max_solver_tasks_per_step);
        # if none have variance, take at most 1 KL-only step so the Solver stays regularized without wasting compute.
        pending_updates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        active_done = 0
        kl_only_done = 0
        for has_var, _, info, task_img, q, s_rolls, s_rewards in pending_updates:
            if has_var:
                if active_done >= a.max_solver_tasks_per_step:
                    continue
                g_mean = sum(s_rewards) / len(s_rewards)
                st_list = [
                    solver_updater.step(
                        image=task_img, prompt=q, completion=r_obj,
                        reward=r_val, baseline=g_mean, group_pos=(g_i, len(s_rolls)),
                    )
                    for g_i, (r_obj, r_val) in enumerate(zip(s_rolls, s_rewards))
                ]
                info["did_solver_update"] = True
                info["solver_grad"] = st_list[-1]["grad_norm"]
                info["solver_kl"] = sum(x["kl_loss"] for x in st_list) / len(st_list)
                active_done += 1
            elif active_done == 0 and kl_only_done == 0 and solver_updater.uses_kl:
                st_list = [
                    solver_updater.step(
                        image=task_img, prompt=q, completion=r_obj,
                        reward=r_val, baseline=r_val, group_pos=(g_i, len(s_rolls)),
                    )
                    for g_i, (r_obj, r_val) in enumerate(zip(s_rolls, s_rewards))
                ]
                info["solver_grad"] = st_list[-1]["grad_norm"]
                info["solver_kl"] = sum(x["kl_loss"] for x in st_list) / len(st_list)
                kl_only_done += 1
            recent_fams.append(info["family"])
            if info["family"] in recent_specs_by_fam:
                recent_specs_by_fam[info["family"]].append(info["spec"])

        # 3. Compute Proposer rewards & LOO advantages, update Proposer (unless frozen)
        prop_rewards = []
        for (status, tup), key_str in zip(parsed, spec_keys):
            if status == "malformed":
                prop_rewards.append(-1.0)
            elif status == "unsupported":
                prop_rewards.append(-0.5)
            else:
                ev = eval_cache[key_str]
                prop_rewards.append(ev["prop_reward"] if "prop_reward" in ev else -0.5)

        advs = compute_loo_advantages(prop_rewards, spec_keys, dup_penalty=a.dup_penalty)
        prop_grad = None
        prop_kl = None
        if not cfg.freeze_proposer:
            p_stats = []
            for idx, (r_obj, adv) in enumerate(zip(prop_rollouts, advs)):
                # Pass advantage directly via reward=adv, baseline=0.0
                p_stats.append(proposer_updater.step(
                    image=ctx_img, prompt=step_prompt, completion=r_obj,
                    reward=adv, baseline=0.0, group_pos=(idx, len(prop_rollouts)),
                ))
            prop_grad = p_stats[-1]["grad_norm"]
            prop_kl = sum(x["kl_loss"] for x in p_stats) / len(p_stats)

        rec = dict(
            step=step,
            proposals=[r.text for r in prop_rollouts],
            statuses=[st for st, _ in parsed],
            valid_frac=sum(st == "valid" for st, _ in parsed) / len(parsed),
            unique_valid=len(step_records),
            prop_rewards=[round(x, 4) for x in prop_rewards],
            prop_advs=[round(x, 4) for x in advs],
            prop_grad=prop_grad,
            prop_kl=prop_kl,
            tasks=step_records,
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step <= 5:
            print(f"[Step {step:04d}] valid={rec['valid_frac']:.2f} uniq={rec['unique_valid']} "
                  f"p_r={[round(x,2) for x in prop_rewards]} "
                  f"tasks={[(t['spec'], t['true_acc']) for t in step_records]}", flush=True)

        if cfg.clear_cache_every > 0 and step % cfg.clear_cache_every == 0:
            torch.cuda.empty_cache()

        if (cfg.save_every and step % cfg.save_every == 0) or step == cfg.total_steps:
            save_ckpt(step)
        if cfg.stop_after_s and step < cfg.total_steps and (time.time() - _PROC_T0) > cfg.stop_after_s:
            if not (cfg.save_every and step % cfg.save_every == 0):
                save_ckpt(step)
            print(f"[StopAfter] Saved step {step} for resume", flush=True)
            break
    else:
        if probe is not None:
            probe.finish(solver)


if __name__ == "__main__":
    main()
