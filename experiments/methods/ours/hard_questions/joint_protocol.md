# Track 2 Protocol — Online Joint Grounded Proposer–Solver Curriculum (2 Dec 2026)

## Motivation & Screen Evidence
In `runs/screen_curr_20261202/` (530 items × 2 backbones, LUMI `24213878` + `24215128`), our 4 zero-supervision
visual reasoning families (`multi_chart`, `geom_visual`, `diagram_flow`, `visual_grid`) showed substantial base
headroom and low blind pass rates on both backbones:
- **Qwen3.5-9B:** greedy `0.734`, sample `0.678`, blind `0.174`, active 4-sample variance `0.387`, mean `4p(1-p) = 0.323`.
  Across the 53 specs, `mean 4p(1-p)` spans `0.00` (saturated/too-hard) to `0.78` (high active signal).
- **Qwen3-VL-8B:** greedy `0.586`, sample `0.576`, blind `0.145`, active 4-sample variance `0.270`, with distinct
  per-spec sweet spots from Qwen3.5-9B.

## Method & Matched Controls
Single shared backbone with two LoRA adapters (`proposer`, `default` Solver; rank 16, alpha 32), qualified
multimodal+EOS Dr. GRPO Solver (`loss_norm=sum`, `const=64`, `lr=3e-5`, fixed `kl_coef=0.04`, `phrase_max_words=12`,
`num_solver_samples=8`, `max_new_tokens=1024`) and leave-one-out REINFORCE Proposer (`k_proposals=4`, marginal
duplicate penalty `-0.25`, `proposer_lr=3e-5`, `proposer_temp=1.2`, fixed `kl_coef=0.04`, rolling family diversity
guard). Every step runs up to 2 unique verified tasks per step (matched across all arms).

### Core Comparison (Qwen3.5-9B primary; Qwen3-VL-8B alongside)
1. **`jc_learned` (3 seeds: 42, 43, 44):** Learned Proposer + Verified Evidence Solver (+ disclosed dual-detector
   COCO `photo_grounded` tasks).
2. **`jc_frozen` (2 seeds: 42, 43):** Exact matched Frozen Proposer (`--freeze_proposer`) + Verified Evidence Solver.
3. **`jc_agree` (2 seeds: 42, 43):** Exact matched Learned Proposer + Majority-Vote Agreement Solver
   (`--solver_label agreement_final`).
4. **`jc_unsup` (1 seed: 42 on same node, plus second seed in follow-up):** Pure zero-tool unsupervised ablation
   (families 1–4 only, NO `--include_photo`, ZERO external detectors).

### Fixed Pre-Registered Gates (Set Before Launch)
1. **Smoke gate (`dev-g`, `24216207`):** Verified 75–100% proposal validity, finite non-zero proposer/solver
   grad norms and KL, clean checkpoint save (`step_00006/SAVE_OK`). Two pre-launch adjustments from the smoke
   (recorded before any full run): (a) use a neutral canvas for the Proposer prompt so the base Proposer explores
   all 5 families rather than defaulting to `photo_exists`, and (b) sort unique valid tasks by active variance and
   `4p(1-p)` before applying `max_solver_tasks_per_step=2` so zero-variance tasks never crowd out active tasks.
   Step settings for full runs: `total_steps=300`, `save_every=100`, `num_solver_samples=6`, `max_new_tokens_solver=768`.
2. **Learnability gate (step 300 endpoint, `runs/probe_joint_20261202/spec.json`, 200 pixel-disjoint items):**
   - `jc_learned` (Qwen3.5-9B) and `jc3_learned` (Qwen3-VL-8B) must pass `HeldoutProbe` (`joint_all` greedy gain
     >= `+0.08`, cutoff increase <= `+0.05`) in >= 2 of 3 seeds before benchmark evaluation.
   - Proposer mechanism check: `learned` must show higher mean valid active-learning yield (share of proposals
     producing non-zero Solver variance / higher mean `4p(1-p)`) than `frozen` in the second half of training.
3. **Benchmark evaluation (if learnability passes):** Frozen 11-benchmark + 16k re-run protocol on step-300 final
   checkpoints only; paired bootstrap vs base (`p < 0.05`), `learned - frozen`, and `learned - agree`.
