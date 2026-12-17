#!/usr/bin/env python3
"""Gate-Enforced Two-Stage Block-Diagonal LoRA Consolidation (GLC-V4, 17 Dec 2026).

Combines Stage-1 grounded perception (pd_ev_guard, r=16, 3/3 PASS on HeldoutProbe Phase D) with
Stage-2 online learned curriculum (v4_learned, r=32, 404 tensors incl. 24 linear_attn + visual.merger,
3/3 PASS on HeldoutProbe V3) via an exact rank-48 block-diagonal LoRA direct sum (zero cross-term
interference). Enforces a mandatory Double-Probe Gate (BOTH HeldoutProbe Phase D AND HeldoutProbe V3
must pass across >= 2/3 seeds) and selects (w_pd*, w_v4*, w_excl*) strictly on held-out probes
before any benchmark evaluation unit can be generated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
EVOLMM_SRC = PROJECT_ROOT / "experiments" / "methods" / "evolmm" / "code" / "src"
for _p in (str(PROJECT_ROOT), str(EVOLMM_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.methods.ours.hard_questions.build_v3_eval import write_16k_units, write_stage1_units  # noqa: E402
from glc.consolidation import block_diagonal_lora_tensors  # noqa: E402

PROJECT = Path(os.environ.get("GLC_PROJECT_ROOT", PROJECT_ROOT))
QWEN35 = Path(os.environ.get("GLC_QWEN35_PATH", "Qwen/Qwen3.5-9B"))
PD_TRAIN_ROOT = Path(os.environ.get("GLC_PD_TRAIN_ROOT", PROJECT / "runs" / "hard_questions_train"))
V4_TRAIN_ROOT = Path(os.environ.get("GLC_V4_TRAIN_ROOT", PROJECT / "runs" / "v4_20261217" / "train"))
GLC_ROOT = Path(os.environ.get("GLC_CONSOLIDATION_ROOT", PROJECT / "runs" / "v4_20261217" / "glc_v4"))

PD_SPEC = Path(os.environ.get("GLC_PD_SPEC", PROJECT / "runs" / "probe_20261202" / "spec.json"))
V3_SPEC = Path(os.environ.get("GLC_V3_SPEC", PROJECT / "runs" / "v3_20261216" / "universe" / "probe_full" / "spec.json"))
PD_STEP0_REF = Path(os.environ.get("GLC_PD_STEP0_REF", PD_TRAIN_ROOT / "pd_ev_guard_s42" / "learnability_step_00000.json"))
V3_STEP0_REF = Path(os.environ.get("GLC_V3_STEP0_REF", V4_TRAIN_ROOT / "v4_learned_s42" / "learnability_step_00000.json"))

CANDIDATES: dict[str, tuple[float, float, float]] = {
    "bal": (0.50, 0.55, 0.85),
    "v4lean": (0.45, 0.65, 0.90),
    "pdlean": (0.55, 0.50, 0.85),
    "fullv4excl": (0.50, 0.60, 1.00),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export_consolidated_adapter(
    pd_peft_dir: Path,
    v4_peft_dir: Path,
    out_run_dir: Path,
    w_pd: float,
    w_v4: float,
    w_excl: float,
    endpoint: int = 80,
) -> Path:
    from safetensors.torch import load_file, save_file

    c1 = json.loads((pd_peft_dir / "adapter_config.json").read_text())
    c2 = json.loads((v4_peft_dir / "adapter_config.json").read_text())
    r1, a1 = int(c1["r"]), float(c1["lora_alpha"])
    r2, a2 = int(c2["r"]), float(c2["lora_alpha"])
    scale = a2 / r2
    if not math.isclose(a1 / r1, scale, rel_tol=1e-6):
        raise ValueError(f"Scaling mismatch: Stage-1 {a1}/{r1} vs Stage-2 {a2}/{r2}")

    t1 = load_file(str(pd_peft_dir / "adapter_model.safetensors"))
    t2 = load_file(str(v4_peft_dir / "adapter_model.safetensors"))
    comb = block_diagonal_lora_tensors(t1, t2, r1, r2, w_pd, w_v4, w_excl)

    # Exact linear-algebra verification on 2 shared + 2 exclusive modules before saving
    a_keys = sorted(k for k in comb if k.endswith(".lora_A.weight"))
    shared_a = [k for k in a_keys if k in t1][:2]
    excl_a = [k for k in a_keys if k not in t1][:2]
    for ka in shared_a + excl_a:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        dw_comb = scale * (comb[kb] @ comb[ka])
        if ka in t1:
            dw_ref = w_pd * scale * (t1[kb].float() @ t1[ka].float()) + w_v4 * scale * (t2[kb].float() @ t2[ka].float())
        else:
            dw_ref = w_excl * scale * (t2[kb].float() @ t2[ka].float())
        err = float((dw_comb - dw_ref).abs().max().item())
        if err > 1e-5:
            raise AssertionError(f"Block-diagonal delta-W mismatch on {ka}: max_abs_err={err}")

    step_dir = out_run_dir / f"step_{endpoint:05d}"
    peft_out = step_dir / "solver_peft"
    peft_out.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(c2)
    cfg_out["r"] = r1 + r2
    cfg_out["lora_alpha"] = int(round(scale * (r1 + r2)))
    (peft_out / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    save_file(comb, str(peft_out / "adapter_model.safetensors"))
    meta = dict(
        pd_peft_dir=str(pd_peft_dir),
        v4_peft_dir=str(v4_peft_dir),
        w_pd=w_pd,
        w_v4=w_v4,
        w_excl=w_excl,
        r_total=r1 + r2,
        lora_alpha=cfg_out["lora_alpha"],
        n_shared_tensors=len(t1),
        n_excl_tensors=len(t2) - len(t1),
    )
    (step_dir / "consolidation_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (step_dir / "SAVE_OK").write_text("ok\n")
    return peft_out


def score_probe_rows(rows: list[dict], spec_path: Path, step0_ref_path: Path, cap: int) -> dict:
    spec = json.loads(spec_path.read_text())
    bank_path = spec_path.parent / spec["bank"]
    base_data = json.loads(step0_ref_path.read_text())
    if base_data["pin"]["spec_sha256"] != sha256_file(spec_path):
        raise ValueError(f"Step-0 spec SHA mismatch for {spec_path}")
    if base_data["pin"]["bank_sha256"] != sha256_file(bank_path):
        raise ValueError(f"Step-0 bank SHA mismatch for {bank_path}")
    if int(base_data["pin"]["cap"]) != int(cap):
        raise ValueError(f"Cap mismatch: ref={base_data['pin']['cap']} vs requested={cap}")

    by_qid = {r["qid"]: r for r in rows}
    baseline = base_data["rows"]
    if len(by_qid) != len(baseline):
        raise ValueError(f"Incomplete probe rows for {spec_path}: got {len(by_qid)}/{len(baseline)}")
    ordered_rows = [by_qid[b["qid"]] for b in baseline]
    pairs = list(zip(ordered_rows, baseline, strict=True))
    kind = spec["kind"]
    target = [(a, b) for a, b in pairs if a["kind"] == kind]
    gain = sum(a["correct"] - b["correct"] for a, b in target) / len(target)
    cut_inc = sum(a["cut"] - b["cut"] for a, b in pairs) / len(pairs)
    by_fam: dict[str, list[float]] = {}
    for a, b in pairs:
        by_fam.setdefault(a.get("family", a["kind"]), []).append(a["correct"] - b["correct"])
    by_fam_gain = {f: round(sum(v) / len(v), 4) for f, v in sorted(by_fam.items())}
    min_gain = float(spec["min_gain"])
    max_cut = float(spec["max_cut_increase"])
    learns = gain >= min_gain or math.isclose(gain, min_gain)
    stable = cut_inc <= max_cut or math.isclose(cut_inc, max_cut)
    return dict(
        pin=base_data["pin"],
        rows=ordered_rows,
        gain=round(gain, 6),
        cut_increase=round(cut_inc, 6),
        by_family_gain=by_fam_gain,
        passed=bool(learns and stable),
    )


def eval_probe_subset(core, adapter_name: str, spec_path: Path, cap: int, score_fn, shard: int = 0, shards: int = 1) -> list[dict]:
    spec = json.loads(spec_path.read_text())
    items = json.loads((spec_path.parent / spec["bank"]).read_text())
    sub_items = [it for i, it in enumerate(items) if i % shards == shard]
    rows = []
    for item in sub_items:
        with Image.open(item["image_path"]) as opened:
            rollout, = core.rollouts(adapter_name, opened.convert("RGB"), item["question"], 1,
                                     max_new_tokens=cap, sample=False)
        credit, _ = score_fn(rollout, item["answer_type"], item["answers"][0])
        rows.append(dict(
            qid=item["qid"],
            kind=item["kind"],
            family=item.get("family", item["kind"]),
            correct=credit,
            cut=not rollout.finished,
        ))
    return rows


def assemble_sharded_double_probe(rdir: Path, shards: int = 8) -> dict:
    out_dual = rdir / "double_probe_step_00080.json"
    out_v3 = rdir / "learnability_step_00080.json"
    if out_dual.is_file() and out_v3.is_file():
        return json.loads(out_dual.read_text())
    pd_rows: list[dict] = []
    v3_rows: list[dict] = []
    for k in range(shards):
        sf = rdir / f"probe_shard_{k:02d}_of_{shards:02d}.json"
        if not sf.is_file():
            raise RuntimeError(f"Missing probe shard: {sf}")
        sdata = json.loads(sf.read_text())
        pd_rows.extend(sdata["pd_rows"])
        v3_rows.extend(sdata["v3_rows"])
    res_pd = score_probe_rows(pd_rows, PD_SPEC, PD_STEP0_REF, cap=1024)
    res_v3 = score_probe_rows(v3_rows, V3_SPEC, V3_STEP0_REF, cap=512)
    dual = dict(
        run=rdir.name,
        pd_gain=res_pd["gain"],
        pd_cut_increase=res_pd["cut_increase"],
        pd_passed=res_pd["passed"],
        v3_gain=res_v3["gain"],
        v3_cut_increase=res_v3["cut_increase"],
        v3_by_family_gain=res_v3["by_family_gain"],
        v3_passed=res_v3["passed"],
        both_passed=bool(res_pd["passed"] and res_v3["passed"]),
    )
    (rdir / "learnability_pd_step_00080.json").write_text(json.dumps(res_pd, indent=2) + "\n")
    out_v3.write_text(json.dumps(res_v3, indent=2) + "\n")
    out_dual.write_text(json.dumps(dual, indent=2) + "\n")
    return dual


def cmd_export_grid(args: argparse.Namespace) -> None:
    grid_root = GLC_ROOT / "grid"
    qdir = GLC_ROOT / "grid_probe_queue"
    qdir.mkdir(parents=True, exist_ok=True)
    n_shards = int(getattr(args, "shards", 8))
    lines = []
    for cname, (w_pd, w_v4, w_excl) in CANDIDATES.items():
        for s in (42, 43, 44):
            pd_dir = PD_TRAIN_ROOT / f"pd_ev_guard_s{s}" / "step_00600" / "solver_peft"
            v4_dir = V4_TRAIN_ROOT / f"v4_learned_s{s}" / "step_00080" / "solver_peft"
            pd_p = json.loads((PD_TRAIN_ROOT / f"pd_ev_guard_s{s}" / "learnability_step_00600.json").read_text())
            v4_p = json.loads((V4_TRAIN_ROOT / f"v4_learned_s{s}" / "learnability_step_00080.json").read_text())
            if not (pd_p.get("passed") and v4_p.get("passed")):
                raise RuntimeError(f"Constituent gate failure on seed {s}: pd={pd_p.get('passed')}, v4={v4_p.get('passed')}")
            rdir = grid_root / f"glc_{cname}_s{s}"
            if not (rdir / "step_00080" / "solver_peft" / "adapter_model.safetensors").is_file():
                export_consolidated_adapter(pd_dir, v4_dir, rdir, w_pd, w_v4, w_excl)
            for k in range(n_shards):
                uid = f"probe__glc_{cname}_s{s}__sh{k:02d}_of_{n_shards:02d}"
                cmd = (
                    f"python3.12 -u {PROJECT}/experiments/methods/ours/hard_questions/consolidate_v4.py "
                    f"probe_one --run_dir {rdir} --shard {k} --shards {n_shards}"
                )
                lines.append(f"{uid}\tours\t{PROJECT}\t{cmd}\n")
    tmp_tsv = qdir / "units.tsv.tmp"
    tmp_tsv.write_text("".join(lines))
    tmp_tsv.replace(qdir / "units.tsv")
    print(f"[GLC-V4] Wrote {len(lines)} sharded Double-Probe units ({n_shards} shards/adapter) -> {qdir / 'units.tsv'}")


def cmd_probe_one(args: argparse.Namespace) -> None:
    import transformers as _tf_init  # noqa: F401
    import transformers.processing_utils as _pu
    _mapping = getattr(_pu, "MODALITY_TO_BASE_CLASS_MAPPING", {})
    if _mapping.get("tokenizer") == ("PreTrainedTokenizerBase", "MistralCommonBackend"):
        _mapping["tokenizer"] = ("PreTrainedTokenizerBase", None)
    _live_tf = sys.modules["transformers"]
    if not hasattr(_live_tf, "AutoModelForVision2Seq"):
        _live_tf.AutoModelForVision2Seq = _live_tf.AutoModelForImageTextToText
    _orig_apply_ct = _pu.ProcessorMixin.apply_chat_template
    def _no_thinking(self, *a_ct, **kw_ct):
        kw_ct.setdefault("enable_thinking", False)
        return _orig_apply_ct(self, *a_ct, **kw_ct)
    _pu.ProcessorMixin.apply_chat_template = _no_thinking

    import train
    from peft import PeftModel

    rdir = Path(args.run_dir)
    shard = int(getattr(args, "shard", 0))
    shards = int(getattr(args, "shards", 1))
    out_dual = rdir / "double_probe_step_00080.json"
    out_v3 = rdir / "learnability_step_00080.json"
    shard_out = rdir / f"probe_shard_{shard:02d}_of_{shards:02d}.json"
    if (out_dual.is_file() and out_v3.is_file()) or (shards > 1 and shard_out.is_file()):
        print(f"[GLC-V4] Already probed {rdir.name} shard {shard}/{shards}")
        return

    peft_dir = rdir / "step_00080" / "solver_peft"
    cfg = train.Config(
        solver_model_name=str(QWEN35),
        proposer_model_name=str(QWEN35),
        device="cuda:0",
        device_map={"": "cuda:0"},
        dtype="bfloat16",
    )
    core = train.VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg, apply_lora=False)
    core.model = PeftModel.from_pretrained(core.model, str(peft_dir)).eval()
    core.is_lora = True
    core.adapter_names = ["default"]
    lora_b = [p for n, p in core.model.named_parameters() if ".lora_B." in n]
    n_nz = sum(1 for p in lora_b if bool(p.detach().abs().max() > 0))
    if n_nz < 190:
        raise RuntimeError(f"Expected >=190 nonzero lora_B tensors on {peft_dir}, got {n_nz}/{len(lora_b)}")
    print(f"[GLC-V4] Loaded {peft_dir}: {n_nz}/{len(lora_b)} nonzero lora_B modules (shard {shard}/{shards})", flush=True)

    pd_rows = eval_probe_subset(core, "default", PD_SPEC, cap=1024, score_fn=train.score_final_rollout, shard=shard, shards=shards)
    v3_rows = eval_probe_subset(core, "default", V3_SPEC, cap=512, score_fn=train.score_final_rollout, shard=shard, shards=shards)
    if shards > 1:
        tmp_sf = shard_out.with_suffix(".json.tmp")
        tmp_sf.write_text(json.dumps(dict(shard=shard, shards=shards, pd_rows=pd_rows, v3_rows=v3_rows), indent=2) + "\n")
        tmp_sf.replace(shard_out)
        print(f"[GLC-V4] {rdir.name} shard {shard}/{shards}: wrote {len(pd_rows)} PD + {len(v3_rows)} V3 rows", flush=True)
        return

    res_pd = score_probe_rows(pd_rows, PD_SPEC, PD_STEP0_REF, cap=1024)
    res_v3 = score_probe_rows(v3_rows, V3_SPEC, V3_STEP0_REF, cap=512)
    dual = dict(
        run=rdir.name,
        pd_gain=res_pd["gain"],
        pd_cut_increase=res_pd["cut_increase"],
        pd_passed=res_pd["passed"],
        v3_gain=res_v3["gain"],
        v3_cut_increase=res_v3["cut_increase"],
        v3_by_family_gain=res_v3["by_family_gain"],
        v3_passed=res_v3["passed"],
        both_passed=bool(res_pd["passed"] and res_v3["passed"]),
    )
    (rdir / "learnability_pd_step_00080.json").write_text(json.dumps(res_pd, indent=2) + "\n")
    out_v3.write_text(json.dumps(res_v3, indent=2) + "\n")
    out_dual.write_text(json.dumps(dual, indent=2) + "\n")
    print(f"[GLC-V4] {rdir.name}: PD={res_pd['gain']:+.4f} ({res_pd['passed']}) | "
          f"V3={res_v3['gain']:+.4f} cut={res_v3['cut_increase']:+.4f} ({res_v3['passed']}) | "
          f"BOTH={dual['both_passed']}", flush=True)


def cmd_select_and_queue(args: argparse.Namespace) -> None:
    grid_root = GLC_ROOT / "grid"
    n_shards = int(getattr(args, "shards", 8))
    summary = {}
    best_cname = None
    best_obj = -1e9
    for cname, weights in CANDIDATES.items():
        per_seed = []
        for s in (42, 43, 44):
            rdir = grid_root / f"glc_{cname}_s{s}"
            per_seed.append(assemble_sharded_double_probe(rdir, shards=n_shards))
        n_both = sum(1 for r in per_seed if r["both_passed"])
        objs = [
            min(r["pd_gain"] - 0.10, r["v3_gain"] - 0.08) - 0.5 * max(0.0, r["v3_cut_increase"])
            for r in per_seed
        ]
        mean_obj = sum(objs) / len(objs)
        summary[cname] = dict(
            weights=weights,
            n_both_passed=n_both,
            admissible=(n_both >= 2),
            mean_pd_gain=round(sum(r["pd_gain"] for r in per_seed) / 3.0, 4),
            mean_v3_gain=round(sum(r["v3_gain"] for r in per_seed) / 3.0, 4),
            mean_v3_cut_inc=round(sum(r["v3_cut_increase"] for r in per_seed) / 3.0, 4),
            mean_dual_margin_obj=round(mean_obj, 5),
            seeds=per_seed,
        )
        if n_both >= 2 and mean_obj > best_obj:
            best_obj = mean_obj
            best_cname = cname

    print(json.dumps(dict(grid_summary=summary, selected=best_cname), indent=2))
    (GLC_ROOT / "double_probe_selection.json").write_text(
        json.dumps(dict(grid_summary=summary, selected=best_cname), indent=2) + "\n"
    )
    if best_cname is None:
        raise SystemExit("[GLC-V4] STOP: Zero candidates passed the mandatory Double-Probe Gate (>=2/3 seeds on BOTH probes).")

    w_pd, w_v4, w_excl = CANDIDATES[best_cname]
    final_train = GLC_ROOT / "train"
    eval_root = GLC_ROOT / "eval"
    ctrl_probe_q = GLC_ROOT / "ctrl_probe_queue"
    ctrl_probe_q.mkdir(parents=True, exist_ok=True)
    ctrl_lines = []
    stage1_written = 0

    # 1. Finalize glc_v4_learned_s{42,43,44} (copy/export + copy verified probe receipts)
    for s in (42, 43, 44):
        src = grid_root / f"glc_{best_cname}_s{s}"
        dst = final_train / f"glc_v4_learned_s{s}"
        pd_dir = PD_TRAIN_ROOT / f"pd_ev_guard_s{s}" / "step_00600" / "solver_peft"
        v4_dir = V4_TRAIN_ROOT / f"v4_learned_s{s}" / "step_00080" / "solver_peft"
        peft_out = export_consolidated_adapter(pd_dir, v4_dir, dst, w_pd, w_v4, w_excl)
        for fn in ("double_probe_step_00080.json", "learnability_pd_step_00080.json", "learnability_step_00080.json"):
            (dst / fn).write_text((src / fn).read_text())
        stage1_written += write_stage1_units(
            eval_root / "queue_s1", QWEN35, f"glc_v4_learned_s{s}_step80", str(peft_out)
        )

    # 2. Export matched glc_v4_frozen_s{42,43,44} and glc_v4_agree_s{42,43} with IDENTICAL (w_pd*, w_v4*, w_excl*)
    for s in (42, 43, 44):
        dst = final_train / f"glc_v4_frozen_s{s}"
        peft_out = export_consolidated_adapter(
            PD_TRAIN_ROOT / f"pd_ev_guard_s{s}" / "step_00600" / "solver_peft",
            V4_TRAIN_ROOT / f"v4_frozen_s{s}" / "step_00080" / "solver_peft",
            dst, w_pd, w_v4, w_excl,
        )
        stage1_written += write_stage1_units(
            eval_root / "queue_s1", QWEN35, f"glc_v4_frozen_s{s}_step80", str(peft_out)
        )
        for k in range(n_shards):
            ctrl_lines.append(
                f"probe__glc_v4_frozen_s{s}__sh{k:02d}_of_{n_shards:02d}\tours\t{PROJECT}\t"
                f"python3.12 -u {PROJECT}/experiments/methods/ours/hard_questions/consolidate_v4.py probe_one --run_dir {dst} --shard {k} --shards {n_shards}\n"
            )

    for s in (42, 43):
        dst = final_train / f"glc_v4_agree_s{s}"
        peft_out = export_consolidated_adapter(
            PD_TRAIN_ROOT / f"pd_agree_s{s}" / "step_00600" / "solver_peft",
            V4_TRAIN_ROOT / f"v4_agree_s{s}" / "step_00080" / "solver_peft",
            dst, w_pd, w_v4, w_excl,
        )
        stage1_written += write_stage1_units(
            eval_root / "queue_s1", QWEN35, f"glc_v4_agree_s{s}_step80", str(peft_out)
        )
        for k in range(n_shards):
            ctrl_lines.append(
                f"probe__glc_v4_agree_s{s}__sh{k:02d}_of_{n_shards:02d}\tours\t{PROJECT}\t"
                f"python3.12 -u {PROJECT}/experiments/methods/ours/hard_questions/consolidate_v4.py probe_one --run_dir {dst} --shard {k} --shards {n_shards}\n"
            )

    (ctrl_probe_q / "units.tsv").write_text("".join(ctrl_lines))
    print(f"[GLC-V4] Selected '{best_cname}'={CANDIDATES[best_cname]}; wrote {stage1_written} Stage-1 units + {len(ctrl_lines)} control probes.")


def cmd_build_16k(args: argparse.Namespace) -> None:
    final_train = GLC_ROOT / "train"
    eval_root = GLC_ROOT / "eval"
    n_16k = 0
    for ep_base in (
        "glc_v4_learned_s42", "glc_v4_learned_s43", "glc_v4_learned_s44",
        "glc_v4_frozen_s42", "glc_v4_frozen_s43", "glc_v4_frozen_s44",
        "glc_v4_agree_s42", "glc_v4_agree_s43",
    ):
        peft_dir = final_train / ep_base / "step_00080" / "solver_peft"
        if not (peft_dir / "adapter_model.safetensors").is_file():
            continue
        n_16k += write_16k_units(
            eval_root / "queue_16k",
            eval_root / "stage1",
            eval_root / "long16k",
            f"{ep_base}_step80",
            QWEN35,
            str(peft_dir),
            per_unit=16,
        )
    print(f"[GLC-V4] new_16k_units_written={n_16k}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export_grid")
    p_exp.add_argument("--shards", type=int, default=8)
    p_one = sub.add_parser("probe_one")
    p_one.add_argument("--run_dir", required=True)
    p_one.add_argument("--shard", type=int, default=0)
    p_one.add_argument("--shards", type=int, default=1)
    p_sel = sub.add_parser("select_and_queue")
    p_sel.add_argument("--shards", type=int, default=8)
    sub.add_parser("build_16k")
    args = p.parse_args()
    {"export_grid": cmd_export_grid, "probe_one": cmd_probe_one,
     "select_and_queue": cmd_select_and_queue, "build_16k": cmd_build_16k}[args.cmd](args)


if __name__ == "__main__":
    main()
