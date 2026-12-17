#!/usr/bin/env python3
"""Gate-Enforced 11-Benchmark Evaluation Queue Builder for Grounded Curriculum V3 (16 Dec 2026).

HARD SCIENTIFIC INVARIANT (AGENTS.md, 26 Nov & 16 Dec 2026):
  Refuses to generate benchmark evaluation units for ANY evidence arm unless its own pre-registered
  HeldoutProbe V3 file (learnability_step_00240.json) exists, matches the pinned spec SHA-256, and has
  passed == True in >= 2/3 seeds (or 2/2 for 2-seed arms). Matched negative controls (frozen/agreement)
  are admitted only when their paired primary evidence arm passes its learnability gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(os.environ.get("GLC_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
MODELS = Path(os.environ.get("GLC_MODELS_DIR", PROJECT / "models"))
QWEN35 = Path(os.environ.get("GLC_QWEN35_PATH", MODELS / "Qwen3.5-9B_c202236235762e1c871ad0ccb60c8ee5ba337b9a"))
QWEN3VL = Path(os.environ.get("GLC_QWEN3VL_PATH", MODELS / "Qwen3-VL-8B-Instruct_0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"))


def sha256_file(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_arm_gate(train_root: Path, runs: list[str], endpoint: int, expected_spec_sha: str, min_pass: int) -> dict:
    verdicts = {}
    n_pass = 0
    for rn in runs:
        rdir = train_root / rn
        ckpt_ok = rdir / f"step_{endpoint:05d}" / "SAVE_OK"
        peft_file = rdir / f"step_{endpoint:05d}" / "solver_peft" / "adapter_model.safetensors"
        probe_file = rdir / f"learnability_step_{endpoint:05d}.json"
        if not (ckpt_ok.is_file() and peft_file.is_file() and probe_file.is_file()):
            verdicts[rn] = dict(ready=False, passed=False)
            continue
        pdata = json.loads(probe_file.read_text())
        actual_sha = pdata.get("pin", {}).get("spec_sha256")
        if actual_sha != expected_spec_sha:
            raise ValueError(f"Spec SHA mismatch on {rn}: {actual_sha} != {expected_spec_sha}")
        passed = bool(pdata.get("passed", False))
        if passed:
            n_pass += 1
        verdicts[rn] = dict(
            ready=True,
            passed=passed,
            gain=round(float(pdata["gain"]), 4),
            cut_increase=round(float(pdata["cut_increase"]), 4),
            by_family_gain=pdata.get("by_family_gain", {}),
            adapter_dir=str((rdir / f"step_{endpoint:05d}" / "solver_peft").resolve()),
        )
    all_ready = all(v["ready"] for v in verdicts.values())
    arm_admitted = all_ready and (n_pass >= min_pass)
    return dict(all_ready=all_ready, n_pass=n_pass, min_pass=min_pass, admitted=arm_admitted, runs=verdicts)


def write_stage1_units(queue_dir: Path, base: Path, endpoint_name: str, adapter_dir: str | None,
                       shards: int = 64, extra_flags: str = "") -> int:
    queue_dir.mkdir(parents=True, exist_ok=True)
    tsv = queue_dir / "units.tsv"
    existing = set()
    if tsv.is_file():
        for ln in tsv.read_text().splitlines():
            if ln.strip():
                existing.add(ln.split("\t", 1)[0])
    out_dir = queue_dir.parent / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_arg = f"--adapter {adapter_dir}" if adapter_dir else ""
    new_lines = []
    for s in range(shards):
        uid = f"{endpoint_name}__s{s:03d}_of_{shards:03d}"
        if uid not in existing:
            cmd = (
                f"python3.12 -u {PROJECT}/experiments/methods/common/eval_peft.py "
                f"--base {base} {ad_arg} --endpoint {endpoint_name} --out {out_dir} "
                f"--shard {s} --shards {shards} {extra_flags}".strip()
            )
            new_lines.append(f"{uid}\tours\t{PROJECT}\t{cmd}\n")
    if new_lines:
        with tsv.open("a", encoding="utf-8") as fh:
            fh.writelines(new_lines)
    return len(new_lines)


def write_16k_units(queue_16k: Path, stage1_root: Path, out_16k: Path, endpoint_name: str,
                    base: Path, adapter_dir: str | None, per_unit: int = 16, extra_flags: str = "") -> int:
    import math
    ans_dir = stage1_root / endpoint_name
    if not ans_dir.is_dir():
        return 0
    last = {}
    for f in sorted(ans_dir.glob("shard_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            last[r["request_id"]] = r
    if len(last) != 27816:
        return 0
    n_cut = sum(1 for r in last.values() if not r["finished"])
    if n_cut == 0:
        return 0
    shards = max(1, math.ceil(n_cut / per_unit))
    queue_16k.mkdir(parents=True, exist_ok=True)
    out_16k.mkdir(parents=True, exist_ok=True)
    tsv = queue_16k / "units.tsv"
    existing = {ln.split("\t", 1)[0] for ln in tsv.read_text().splitlines() if ln.strip()} if tsv.is_file() else set()
    ad_arg = f"--adapter {adapter_dir}" if adapter_dir else ""
    new_lines = []
    for s in range(shards):
        uid = f"{endpoint_name}__16k_s{s:03d}_of_{shards:03d}"
        if uid not in existing:
            cmd = (
                f"python3.12 -u {PROJECT}/experiments/methods/common/eval_peft.py "
                f"--base {base} {ad_arg} --endpoint {endpoint_name} --out {out_16k} "
                f"--redo_cutoff {ans_dir} --max_new_tokens 16384 --shard {s} --shards {shards} {extra_flags}".strip()
            )
            new_lines.append(f"{uid}\tours\t{PROJECT}\t{cmd}\n")
    if new_lines:
        with tsv.open("a", encoding="utf-8") as fh:
            fh.writelines(new_lines)
    return len(new_lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--universe_dir", type=Path, required=True)
    p.add_argument("--train_root", type=Path, required=True)
    p.add_argument("--eval_root", type=Path, required=True)
    p.add_argument("--prefix", default="v3", choices=["v3", "v4"])
    p.add_argument("--endpoint", type=int, default=100)
    p.add_argument("--shards", type=int, default=64)
    p.add_argument("--include_brief_ctrl", action="store_true")
    p.add_argument("--build_16k", action="store_true")
    a = p.parse_args()

    pfx = a.prefix
    full_spec_sha = sha256_file(a.universe_dir / "probe_full/spec.json")
    unsup_spec_sha = sha256_file(a.universe_dir / "probe_unsup/spec.json")

    agree_q35_names = [f"{pfx}_agree_s42", f"{pfx}_agree_s43"] + ([f"{pfx}_agree_s44"] if pfx == "v3" else [])
    agree_q3vl_names = [f"{pfx}q3_agree_s42"] + ([f"{pfx}q3_agree_s43"] if pfx == "v3" else [])

    q35_learned = verify_arm_gate(a.train_root, [f"{pfx}_learned_s42", f"{pfx}_learned_s43", f"{pfx}_learned_s44"], a.endpoint, full_spec_sha, min_pass=2)
    q35_frozen = verify_arm_gate(a.train_root, [f"{pfx}_frozen_s42", f"{pfx}_frozen_s43", f"{pfx}_frozen_s44"], a.endpoint, full_spec_sha, min_pass=0)
    q35_agree = verify_arm_gate(a.train_root, agree_q35_names, a.endpoint, full_spec_sha, min_pass=0)
    q35_unsup = verify_arm_gate(a.train_root, [f"{pfx}_unsup_s42", f"{pfx}_unsup_s43"], a.endpoint, unsup_spec_sha, min_pass=2)

    q3vl_learned = verify_arm_gate(a.train_root, [f"{pfx}q3_learned_s42", f"{pfx}q3_learned_s43", f"{pfx}q3_learned_s44"], a.endpoint, full_spec_sha, min_pass=2)
    q3vl_frozen = verify_arm_gate(a.train_root, [f"{pfx}q3_frozen_s42", f"{pfx}q3_frozen_s43"], a.endpoint, full_spec_sha, min_pass=0)
    q3vl_agree = verify_arm_gate(a.train_root, agree_q3vl_names, a.endpoint, full_spec_sha, min_pass=0)

    report = dict(
        q35_learned=q35_learned,
        q35_frozen=q35_frozen,
        q35_agree=q35_agree,
        q35_unsup=q35_unsup,
        q3vl_learned=q3vl_learned,
        q3vl_frozen=q3vl_frozen,
        q3vl_agree=q3vl_agree,
        admitted_endpoints=[],
    )

    queue_s1 = a.eval_root / "queue_s1"
    queue_16k = a.eval_root / "queue_16k"
    stage1_dir = a.eval_root / "stage1"
    out_16k = a.eval_root / "long16k"
    a.eval_root.mkdir(parents=True, exist_ok=True)
    total_units = 0
    total_16k = 0

    def _register(base_m: Path, ep_name: str, ad_dir: str | None, extra: str = "", per_16k: int = 16):
        nonlocal total_units, total_16k
        total_units += write_stage1_units(queue_s1, base_m, ep_name, ad_dir, a.shards, extra)
        if a.build_16k:
            total_16k += write_16k_units(queue_16k, stage1_dir, out_16k, ep_name, base_m, ad_dir, per_16k, extra)
        report["admitted_endpoints"].append(ep_name)

    if a.include_brief_ctrl:
        _register(QWEN35, "base_qwen35_brief", None, "--brief_reasoning --max_new_tokens 2048", per_16k=16)
        _register(QWEN3VL, "base_qwen3vl_brief", None, "--brief_reasoning --max_new_tokens 2048", per_16k=8)

    # Gate-enforced admission for Qwen3.5-9B main + matched controls
    if q35_learned["admitted"]:
        for grp in (q35_learned, q35_frozen, q35_agree):
            for rn, info in grp["runs"].items():
                if info["ready"]:
                    _register(QWEN35, f"{rn}_step{a.endpoint}", info["adapter_dir"], per_16k=16)

    if q35_unsup["admitted"]:
        for rn, info in q35_unsup["runs"].items():
            _register(QWEN35, f"{rn}_step{a.endpoint}", info["adapter_dir"], per_16k=16)

    # Gate-enforced admission for Qwen3-VL-8B main + matched controls
    if q3vl_learned["admitted"]:
        for grp in (q3vl_learned, q3vl_frozen, q3vl_agree):
            for rn, info in grp["runs"].items():
                if info["ready"]:
                    _register(QWEN3VL, f"{rn}_step{a.endpoint}", info["adapter_dir"], per_16k=8)

    report["new_stage1_units_written"] = total_units
    report["new_16k_units_written"] = total_16k
    (a.eval_root / "gate_admission_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
