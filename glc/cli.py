"""Unified Command-Line Interface (`glc` / `python -m glc`) for Grounded Learning Curriculum."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from glc import __version__
from glc.consolidation import consolidate_peft_adapters
from glc.pipelines import (
    CURRICULUM_SCRIPT,
    EVAL_PEFT_SCRIPT,
    JOINT_TRAIN_SCRIPT,
    PAIRED_TEST_SCRIPT,
    ROOT,
    SCORE_FINAL_SCRIPT,
    run_script,
)


def _cmd_list_adapters(_args: argparse.Namespace) -> int:
    manifest_path = ROOT / "release" / "MANIFEST.json"
    if not manifest_path.is_file():
        print("No release/MANIFEST.json found yet. Run package_release.py to generate it.")
        return 1
    data = json.loads(manifest_path.read_text())
    print(f"{'ADAPTER ID':38s} {'BACKBONE':13s} {'AVG11':>7s} {'PROBE GAIN':>11s} {'PASSED':>7s}")
    print("-" * 82)
    for item in data.get("adapters", []):
        avg = f"{item['avg11']:.2f}" if item.get("avg11") is not None else "pending"
        gate = item.get("learnability_gate", {})
        gain = f"{gate.get('gain', 0.0):+.4f}"
        passed = str(gate.get("passed", False))
        print(f"{item['adapter_id']:38s} {item['backbone']:13s} {avg:>7s} {gain:>11s} {passed:>7s}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from glc.inference import GroundedVLM

    vlm = GroundedVLM(
        base_model=args.base,
        adapter_path=args.adapter,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    pred = vlm.predict(
        image=args.image,
        question=args.question,
        max_new_tokens=args.max_new_tokens,
        rerun_cutoff_tokens=args.rerun_cutoff_tokens,
    )
    out = dict(
        final_answer=pred.final_answer,
        finished=pred.finished,
        num_tokens=pred.num_tokens,
        raw_text=pred.raw_text,
    )
    print(json.dumps(out, indent=2))
    return 0


def _cmd_consolidate(args: argparse.Namespace) -> int:
    out = consolidate_peft_adapters(
        stage1_dir=args.stage1_adapter,
        stage2_dir=args.stage2_adapter,
        output_dir=args.output_dir,
        w_stage1=args.w_stage1,
        w_stage2=args.w_stage2,
        w_stage2_exclusive=args.w_stage2_exclusive,
    )
    print(f"Exported verified rank-(r1+r2) block-diagonal PEFT adapter to: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="glc",
        description="Grounded Learning Curriculum (GLC) for Self-Evolving Large Multimodal Models",
    )
    p.add_argument("--version", action="version", version=f"glc {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list-adapters", help="List all gate-verified released PEFT adapters in release/MANIFEST.json")

    p_pred = sub.add_parser("predict", help="Run standalone multimodal inference with a released PEFT adapter")
    p_pred.add_argument("--base", default="Qwen/Qwen3.5-9B", help="Base VLM HuggingFace ID or local path")
    p_pred.add_argument("--adapter", default=None, help="Path to released PEFT adapter directory")
    p_pred.add_argument("--image", required=True, help="Path to input image")
    p_pred.add_argument("--question", required=True, help="Question text")
    p_pred.add_argument("--device", default="cuda:0")
    p_pred.add_argument("--dtype", default="bfloat16")
    p_pred.add_argument("--max-new-tokens", type=int, default=512)
    p_pred.add_argument("--rerun-cutoff-tokens", type=int, default=16384)
    p_pred.add_argument("--local-files-only", action="store_true")

    p_cons = sub.add_parser("consolidate", help="Combine Stage-1 and Stage-2 PEFT adapters via block-diagonal direct sum")
    p_cons.add_argument("--stage1-adapter", required=True, help="Stage-1 PEFT directory (e.g. Grounded Bank r=16)")
    p_cons.add_argument("--stage2-adapter", required=True, help="Stage-2 PEFT directory (e.g. Online Joint V4 r=32)")
    p_cons.add_argument("--output-dir", required=True, help="Destination PEFT directory (rank r1+r2)")
    p_cons.add_argument("--w-stage1", type=float, default=0.50)
    p_cons.add_argument("--w-stage2", type=float, default=0.55)
    p_cons.add_argument("--w-stage2-exclusive", type=float, default=0.85)

    for name, hlp in (
        ("curriculum", "Build grounded high-res task pools and pixel-disjoint HeldoutProbe (forwards to v3_curriculum.py)"),
        ("train-joint", "Run distributed multi-domain Proposer-Solver RL (forwards to v3_joint_train.py)"),
        ("evaluate", "Run frozen 11-benchmark / 16k cutoff evaluation (forwards to eval_peft.py)"),
        ("score", "Score 11-benchmark Stage-1 + 16k outputs under final-answer rule (forwards to score_final.py)"),
        ("paired-test", "Run 10,000-resample paired bootstrap test vs base (forwards to paired_test.py)"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("passthrough", nargs=argparse.REMAINDER, help="Arguments forwarded to underlying module")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list-adapters":
        return _cmd_list_adapters(args)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "consolidate":
        return _cmd_consolidate(args)

    fwd = list(args.passthrough)
    if fwd and fwd[0] == "--":
        fwd = fwd[1:]
    script_map = {
        "curriculum": CURRICULUM_SCRIPT,
        "train-joint": JOINT_TRAIN_SCRIPT,
        "evaluate": EVAL_PEFT_SCRIPT,
        "score": SCORE_FINAL_SCRIPT,
        "paired-test": PAIRED_TEST_SCRIPT,
    }
    return run_script(script_map[args.command], fwd)


if __name__ == "__main__":
    sys.exit(main())
