# Grounded Curriculum V3 Protocol — High-Resolution Multi-Domain Distributed Proposer–Solver RL (16 Dec 2026)

## 1. Scientific Question & Missing Evidence
Our Dec 16 audit (`PROGRESS.md`) identified three concrete limitations of V1/V2:
1. **Architecture & Optimizer Handicaps:** Qwen3.5-9B uses Gated-DeltaNet `linear_attn` on 24 of its 32 layers (75%), which were left completely frozen by `DEFAULT_LORA_TARGETS`, alongside `visual.merger` on both Qwen3.5-9B and Qwen3-VL-8B. Furthermore, `B=1` single-question AdamW updates with constant LR and un-skipped `zero_var` KL decay erased learned adapters on solved steps, while `loss_norm="sum"` penalized multi-token visual verification in KL by sequence length and shrank 2-token perception gradients by $32\times$.
2. **Proposer Blindness & Pre-Screening Confound:** In `joint_proposer_solver.py`, the Proposer was fed a blank gray `256x256` canvas over an already offline-screened photo bank with best-of-4 oracle filtering, giving the Frozen Proposer free screening and preventing the Learned Proposer from demonstrating downstream sample-efficiency gains.
3. **Low-Resolution COCO Substrate & Format Suppression:** Relying on `640x480` 80-class COCO snapshots missed real multi-series/Statista charts and dense `1024x768` real-world scenes, while `phrase_max_words=12` blocked arithmetic scratchpads on real ChartQA questions and zero exploration on `yesno` locked HallusionBench at 2-token snap guesses (`4.1%` reasoned).

This pre-registered study tests **Grounded Curriculum V3**, replacing COCO completely with high-resolution (`1024x768` OpenImages v3 + `800x600+` real ChartQA-train DePlot charts + `160 DPI` scientific/geometric/counterfactual environments, strictly zero human QA labels and zero benchmark image overlap) in an 8-GCD distributed Proposer–Solver RL loop.

## 2. Closest Prior Art & Controls
- **Prior art:** EvoLMM, VISE, CVPD, MM-Zero (evaluated under the identical frozen 16k protocol), VQS (self-parsed fixed curriculum), DAPO (zero-variance dynamic sampling), and Dr. GRPO.
- **Exact Matched Controls (identical codebase, LoRA targets, `r=32, alpha=64`, 8-GCD minibatching, `T=100` outer steps = `1,600` proposals & up to `1,600` Solver task groups = `12,800` visual rollouts/seed, `--max_new_tokens_solver 512`, `lr=5e-5` cosine, `G=8` Solver rollouts):**
  1. **`v3_learned` (Qwen3.5-9B, seeds 42, 43, 44):** Image-conditioned Learned Proposer + Verified Evidence Solver.
  2. **`v3_frozen` (Qwen3.5-9B, seeds 42, 43, 44):** Exact matched `--freeze_proposer` on the identical unscreened V3 universe and rollout cap.
  3. **`v3_agree` (Qwen3.5-9B, seeds 42, 43, 44):** Exact matched Learned Proposer + Majority-Vote Agreement Solver (`--solver_label agreement_final`).
  4. **`v3_unsup` (Qwen3.5-9B, seeds 42, 43):** Strict `--zero_tool` purely programmatic ablation (`prog_chart + sci_diagram_geom + visual_verify`; zero DePlot, zero detectors, zero depth, zero OCR).
  5. **`v3q3_learned` (Qwen3-VL-8B, seeds 42, 43, 44)** vs **`v3q3_frozen` (seeds 42, 43)** vs **`v3q3_agree` (seeds 42, 43)**: Second-backbone replication.
  6. **Base Brief-Reasoning Prompt Control (`base_qwen35_brief_reason`, `base_qwen3vl_brief_reason`):** Untouched base models evaluated with a concise brief-reasoning instruction + 16k cutoff re-run, bounding prompt-only style gains.

## 3. Fixed Pre-Registered Gates (Enforced Before Any Benchmark Evaluation)
1. **Qualification & Zero-Overlap Gate (`qualify_v3_rocm.py`):**
   - `exact_file == 0`, `exact_rgb == 0`, and `true_near_duplicates == 0` across all V3 train and probe images vs all 12,103 benchmark files (27,816 requests).
   - 100% of LoRA tensors (`404` on Qwen3.5-9B, `520` on Qwen3-VL-8B) have finite, non-zero gradients; exported `solver_peft` matches `eval_peft.py` greedy token IDs bit-for-bit.
2. **Step-0 Per-Family Headroom Gate (`HeldoutProbe` V3 `preflight`):**
   - `probe_full` (320 pixel-disjoint items: 80 `real_chart`, 80 `openimages_scene`, 80 `sci_diagram_geom`, 80 `visual_verify`) and `probe_unsup` (240 pixel-disjoint items across the 3 zero-tool domains) must satisfy `per_family_min_headroom >= 0.15` and overall `headroom >= 0.20` at Step 0 before training proceeds.
3. **Endpoint Learnability Gate (`HeldoutProbe` V3 `finish` at sole declared endpoint `step_00100`):**
   - Overall greedy probe gain `>= +0.08` AND cutoff increase `<= +0.05` in `>= 2/3` seeds (or `2/2` for 2-seed arms).
   - **Strict rule (`AGENTS.md`):** No evidence arm that fails its `HeldoutProbe` V3 gate is benchmark-evaluated. (Matched negative controls `v3_agree` / `v3_frozen` are evaluated alongside passing `v3_learned` for the controlled causal contrast, with all probe numbers reported.)
4. **Benchmark Evaluation Protocol:**
   - Frozen 11-benchmark protocol (`eval_peft.py`, greedy, thinking off, direct prompts, 16,384-token cutoff re-run where unfinished = wrong, `score_final.py` + 10,000-resample two-sided `paired_test.py`) on `step_00100/solver_peft` only.

## 4. Finite Compute Budget
- OpenImages 21,953-image perception extraction: ~12 GCD-h (`dev-g`).
- Qualification + step-0 preflight: ~4 GCD-h (`dev-g`).
- Training (18 runs × 8 GCDs × ~2.6 h): ~375 GCD-h (`dev-g` / `standard-g`).
- Frozen 11-benchmark Stage-1 + 16k evaluation (~18 endpoints + 2 brief-reasoning controls): ~450 GCD-h.
- Total bounded budget: ~840 GCD-h (<0.2% of project allocation).
