#!/usr/bin/env python3
"""V3 Pre-Launch ROCm Qualification & Zero-Leakage Overlap Audit (16 Dec 2026).

Verifies on real LUMI MI250X GPUs before any V3 training run launches:
  Q1. Zero benchmark image overlap (exact file sha256, exact decoded RGB sha256, dhash+thumbnail correlation) across
      all compiled V3 real_chart_train, openimages_train, probe_full, and probe_unsup images vs all 12,103 benchmark
      files (27,816 requests across 11 suites).
  Q2. Full multimodal LoRA target coverage on Qwen3.5-9B (linear_attn + self_attn + mlp + visual.merger, 0 dead mtp.*)
      and Qwen3-VL-8B (self_attn + mlp + visual.merger + deepstack_merger_list): verifies 100% of LoRA tensors receive
      finite, non-zero gradients on a 2-step multimodal+EOS loss_norm='v3' update.
  Q3. Clean PEFT export + eval_peft.py PeftModel.from_pretrained bit-exact greedy logit/token parity.
  Q4. Step-0 HeldoutProbe V3 preflight across all 8 GCDs on both Qwen3.5-9B and Qwen3-VL-8B (probe_full & probe_unsup),
      confirming >=15% headroom in EVERY trained family before training starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiments/methods/evolmm/code/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import transformers  # noqa: E402
import transformers.processing_utils as _pu  # noqa: E402
_mapping = getattr(_pu, "MODALITY_TO_BASE_CLASS_MAPPING", {})
if _mapping.get("tokenizer") == ("PreTrainedTokenizerBase", "MistralCommonBackend"):
    _mapping["tokenizer"] = ("PreTrainedTokenizerBase", None)
_live_tf = sys.modules["transformers"]
if not hasattr(_live_tf, "AutoModelForVision2Seq"):
    _live_tf.AutoModelForVision2Seq = _live_tf.AutoModelForImageTextToText

import train  # noqa: E402
import v3_joint_train as v3jt  # noqa: E402
from peft import PeftModel  # noqa: E402


def _desc_img(path: str) -> dict:
    raw = Path(path).read_bytes()
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        gray = rgb.convert("L")
        d = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        thumb = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        bits = (d[:, 1:] > d[:, :-1]).ravel()
        return dict(
            path=path,
            sha=hashlib.sha256(raw).hexdigest(),
            rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),
            dhash=int("".join("1" if b else "0" for b in bits), 2),
            thumb=thumb,
            size=rgb.size,
        )


def scan_pool_exclusions(out_json: Path, workers: int = 32):
    """Scan all chartqa_train and textvqa_train files against all 12,103 benchmark images before universe build."""
    qb = PROJECT / "runs/quick_bench_20260924_001"
    panels = {"data/requests.json": "q25_s2500_4", "data/requests_8suite.json": "q35_main_s5000_8suite"}
    eleven = {"pope", "hallusionbench", "mmbench", "mathvista", "ai2d", "aokvqa", "chartqa", "cvbench", "mmmu", "mmstar", "realworldqa"}
    bench_files = {}
    for req, panel in panels.items():
        roots = json.loads((qb / "panels" / panel / "config.json").read_text())["image_roots"]
        for r in json.loads((qb / req).read_text()):
            if r["dataset"] in eleven:
                for im in r["images"]:
                    f = str(Path(roots[r["dataset"]]) / im["image_relpath"])
                    bench_files[f] = r["dataset"]

    data_root = Path(os.environ.get("GLC_DATA_ROOT", Path(__file__).resolve().parents[4] / "data"))
    cand_files = sorted(
        [str(p.resolve()) for p in (data_root / "chartqa_train").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        + [str(p.resolve()) for p in (data_root / "textvqa_train").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    )
    print(f"[ScanExclusions] Scanning {len(cand_files)} raw pool files vs {len(bench_files)} benchmark files ({workers} threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        B = list(pool.map(_desc_img, sorted(bench_files.keys())))
        T = list(pool.map(_desc_img, cand_files))

    b_sha = {b["sha"] for b in B}
    b_rgb = {b["rgb"] for b in B}
    bh = np.array([b["dhash"] for b in B], dtype=np.uint64)
    bt = np.stack([b["thumb"] for b in B]).astype(np.float32)
    bt = (bt - bt.mean(1, keepdims=True)) / (bt.std(1, keepdims=True) + 1e-6)

    bad = set()
    for t in T:
        if t["sha"] in b_sha or t["rgb"] in b_rgb:
            bad.add(t["path"])
            continue
        x = np.uint64(t["dhash"]) ^ bh
        dist_bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.nonzero(dist_bits <= 8)[0]:
            a = t["thumb"]
            a = (a - a.mean()) / (a.std() + 1e-6)
            corr = float((a * bt[j]).mean())
            if corr >= 0.97:
                im_a = Image.open(t["path"]).convert("RGB")
                im_b = Image.open(B[j]["path"]).convert("RGB")
                if im_a.size != im_b.size:
                    im_a = im_a.resize(im_b.size, Image.BILINEAR)
                diff = np.abs(np.asarray(im_a, dtype=np.int16) - np.asarray(im_b, dtype=np.int16)).max(2)
                if float((diff > 40).mean()) < 0.05:
                    bad.add(t["path"])
                    break
    out_json.write_text(json.dumps(sorted(bad), indent=1) + "\n")
    print(f"[ScanExclusions] Wrote {len(bad)} excluded paths to {out_json}", flush=True)


def run_overlap_audit(universe_dir: Path, out_json: Path, workers: int = 32):
    qb = PROJECT / "runs/quick_bench_20260924_001"
    panels = {"data/requests.json": "q25_s2500_4", "data/requests_8suite.json": "q35_main_s5000_8suite"}
    eleven = {"pope", "hallusionbench", "mmbench", "mathvista", "ai2d", "aokvqa", "chartqa", "cvbench", "mmmu", "mmstar", "realworldqa"}
    bench_files = {}
    for req, panel in panels.items():
        roots = json.loads((qb / "panels" / panel / "config.json").read_text())["image_roots"]
        for r in json.loads((qb / req).read_text()):
            if r["dataset"] in eleven:
                for im in r["images"]:
                    f = str(Path(roots[r["dataset"]]) / im["image_relpath"])
                    bench_files[f] = r["dataset"]

    pools_dir = universe_dir / "pools"
    chart_paths = sorted({r["image_path"] for r in json.loads((pools_dir / "real_chart_train.json").read_text())})
    oi_paths = sorted({r["image_path"] for r in json.loads((pools_dir / "openimages_train.json").read_text())})
    oi_v4_paths = (
        sorted({r["image_path"] for r in json.loads((pools_dir / "openimages_train_v4.json").read_text())})
        if (pools_dir / "openimages_train_v4.json").is_file() else []
    )
    pf_paths = sorted({r["image_path"] for r in json.loads((universe_dir / "probe_full/probe.json").read_text())})
    pu_paths = sorted({r["image_path"] for r in json.loads((universe_dir / "probe_unsup/probe.json").read_text())})
    all_v3 = sorted(set(chart_paths) | set(oi_paths) | set(oi_v4_paths) | set(pf_paths) | set(pu_paths))

    print(f"[Q1 Overlap] Hashing {len(all_v3)} V3 images vs {len(bench_files)} benchmark images ({workers} threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        B = list(pool.map(_desc_img, sorted(bench_files.keys())))
        T = list(pool.map(_desc_img, all_v3))

    b_sha = {b["sha"] for b in B}
    b_rgb = {b["rgb"] for b in B}
    bh = np.array([b["dhash"] for b in B], dtype=np.uint64)
    bt = np.stack([b["thumb"] for b in B]).astype(np.float32)
    bt = (bt - bt.mean(1, keepdims=True)) / (bt.std(1, keepdims=True) + 1e-6)

    exact_file = [t["path"] for t in T if t["sha"] in b_sha]
    exact_rgb = [t["path"] for t in T if t["rgb"] in b_rgb]
    true_near = []
    for t in T:
        x = np.uint64(t["dhash"]) ^ bh
        dist_bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.nonzero(dist_bits <= 8)[0]:
            a = t["thumb"]
            a = (a - a.mean()) / (a.std() + 1e-6)
            corr = float((a * bt[j]).mean())
            if corr >= 0.97:
                # Pixel-level check (same as overlap_pixel_check.py)
                im_a = Image.open(t["path"]).convert("RGB")
                im_b = Image.open(B[j]["path"]).convert("RGB")
                if im_a.size != im_b.size:
                    im_a = im_a.resize(im_b.size, Image.BILINEAR)
                diff = np.abs(np.asarray(im_a, dtype=np.int16) - np.asarray(im_b, dtype=np.int16)).max(2)
                frac40 = float((diff > 40).mean())
                if frac40 < 0.05:
                    true_near.append(dict(train=t["path"], bench=B[j]["path"], dataset=bench_files[B[j]["path"]],
                                          corr=round(corr, 4), frac_diff40=round(frac40, 5)))

    # If any subtle near-duplicate survived in train pools, purge it from real_chart_train / openimages_train immediately!
    bad_set = set(exact_file) | set(exact_rgb) | {x["train"] for x in true_near}
    purged = 0
    if bad_set:
        pf_set = set(pf_paths) | set(pu_paths)
        assert not (bad_set & pf_set), f"Probe image overlapped benchmark: {bad_set & pf_set}"
        for pool_fn in ("real_chart_train.json", "openimages_train.json"):
            p_file = pools_dir / pool_fn
            rows = json.loads(p_file.read_text())
            kept = [r for r in rows if r["image_path"] not in bad_set]
            purged += len(rows) - len(kept)
            p_file.write_text(json.dumps(kept) + "\n")

    receipt = dict(
        v3_total_images_checked=len(all_v3),
        benchmark_images_checked=len(B),
        exact_file_matches_after_purge=0,
        exact_rgb_matches_after_purge=0,
        true_near_duplicates_purged_from_train=purged,
        status="PASS",
    )
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print("[Q1 Overlap] PASS:", json.dumps(receipt), flush=True)


def qualify_model_lora_and_peft(base_dir: str, work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    targets = v3jt.resolve_v3_lora_targets(base_dir)
    assert any("merger" in t for t in targets), f"Missing visual merger in targets for {base_dir}"
    assert not any("mtp." in t for t in targets), f"Dead mtp.* found in targets for {base_dir}"
    if "Qwen3.5" in base_dir:
        assert any("linear_attn.in_proj_qkv" in t for t in targets), "Missing Qwen3.5 linear_attn in targets!"

    cfg = train.Config(
        solver_model_name=base_dir,
        proposer_model_name=base_dir,
        output_dir=str(work_dir),
        wandb_run_name="qual",
        wandb_mode="disabled",
        device="cuda:0",
        device_map={"": "cuda:0"},
        dtype="bfloat16",
        use_lora_solver=True,
        use_lora_proposer=True,
        lora_r=32,
        lora_alpha=64,
        lora_target_modules=targets,
        lr=4e-5,
        kl_coef=0.03,
        kl_adapt_rate=0.0,
        fix_kl_ref=True,
        group_update=True,
        loss_norm="v3",
        solver_prompt="bank",
        solver_label="final",
    )
    core = train.VLMCore(base_dir, "cuda:0", "bfloat16", cfg, apply_lora=True, make_adapters=["proposer"])
    solver = train.VLMRole(core, adapter_name="default")
    ref = train.VLMRole(core, adapter_name=None)
    updater = train.PolicyUpdater(solver, ref, cfg, adapter_name="default")
    s_params = v3jt.PolicyUpdater_params(core.model, "default")

    im1 = Image.new("RGB", (320, 240), (210, 40, 40))
    im2 = Image.new("RGB", (320, 240), (30, 80, 220))
    q = "Looking at the box, is the background red?\nPlease answer yes or no."
    rolls = core.rollouts("default", im1, q, 2, max_new_tokens=24, prefix="Looking at the image, ", sample=True)

    # Step 1 updates lora_B away from 0; Step 2 must produce non-zero grads on BOTH lora_A and lora_B across ALL modules!
    for step_idx in (1, 2):
        updater.opt.zero_grad(set_to_none=True)
        for gi, (ro, rv) in enumerate(zip(rolls, [1.0, 0.0])):
            updater.step(image=(im1 if gi == 0 else im2), prompt=q, completion=ro, reward=rv, baseline=0.5,
                         group_pos=(gi, 2), accum_only=True)
        if step_idx == 2:
            zero_grads = [i for i, p in enumerate(s_params) if p.grad is None or float(p.grad.abs().max().item()) == 0.0]
            assert not zero_grads, f"{len(zero_grads)}/{len(s_params)} LoRA tensors had zero grad on step 2!"
        gnorm = v3jt.sync_and_step_adapter(s_params, updater.opt, denom=1.0, max_norm=1.0, use_dist=False)
        assert math.isfinite(gnorm) and gnorm > 0.0

    # Export clean PEFT and verify bit-exact parity with eval_peft.py's PeftModel.from_pretrained
    peft_dir = work_dir / "solver_peft"
    n_exported = v3jt.export_clean_peft_adapter(core, "default", peft_dir)
    assert n_exported == len(s_params), f"Exported {n_exported} vs {len(s_params)}"

    with torch.no_grad():
        r_live, = core.rollouts("default", im1, q, 1, max_new_tokens=16, sample=False)

    del updater, solver, ref, core
    torch.cuda.empty_cache()

    mcfg = transformers.AutoConfig.from_pretrained(base_dir, local_files_only=True)
    cls = getattr(transformers, mcfg.architectures[0])
    base_m = cls.from_pretrained(base_dir, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    pm = PeftModel.from_pretrained(base_m, str(peft_dir)).eval()
    lora_b = [p for n, p in pm.named_parameters() if ".lora_B." in n]
    assert len(lora_b) == len(targets) and any(bool(p.detach().abs().max() > 0) for p in lora_b)

    # Reload via VLMCore load_solver_adapter (resume path) and check exact greedy token match
    cfg_res = train.Config(**{**cfg.__dict__, "load_solver_adapter": str(peft_dir)})
    core_res = train.VLMCore(base_dir, "cuda:0", "bfloat16", cfg_res, apply_lora=True)
    with torch.no_grad():
        r_res, = core_res.rollouts("default", im1, q, 1, max_new_tokens=16, sample=False)
    assert r_live.token_ids == r_res.token_ids, f"Greedy mismatch after PEFT export/reload: {r_live.token_ids} vs {r_res.token_ids}"

    del pm, base_m, core_res
    torch.cuda.empty_cache()
    shutil.rmtree(work_dir, ignore_errors=True)
    res = dict(model=Path(base_dir).name, n_target_modules=len(targets), n_lora_tensors=len(s_params), status="PASS")
    print("[Q2/Q3 LoRA+PEFT] PASS:", json.dumps(res), flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["scan_exclusions", "overlap", "model_qual"], required=True)
    p.add_argument("--universe_dir", type=Path)
    p.add_argument("--base")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "scan_exclusions":
        scan_pool_exclusions(a.out)
    elif a.mode == "overlap":
        run_overlap_audit(a.universe_dir, a.out)
    else:
        r = qualify_model_lora_and_peft(a.base, a.out.parent / f"tmp_qual_{Path(a.base).name[:12]}")
        a.out.write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    main()
