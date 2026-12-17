# Hard questions: method-phase studies (from 21 Nov 2026)

Goal (PROGRESS.md section 1): a self-evolving method that significantly beats Qwen3.5-9B's own base on avg11.
The question for these studies is which question sources are hard for the Solver *and* correctly answered, and
whether training on them helps.

| Study | Protocol | Code | Run dir (LUMI scratch `runs/`) | Supervision |
|---|---|---|---|---|
| Test 1, stage A: objects + pasted counts | `test1_protocol.md` | `hard_bank.py` | `hard_bank_20261121` | Narrow tools (RT-DETR, OWLv2, LLMDet, SAM), disclosed |
| Test 1, stage A2: text (left/right, above, closer failed the COCO label check) | `test1_protocol.md` + `stage_a2.py` docstring | `stage_a2.py` | `hard_bank_a2_20261121` | Narrow tools (+ Depth Anything V2, Florence-2), disclosed |
| Fully unsupervised check 1: text / patches / charts built by code | `built_env_protocol.md` | `built_env.py` | `built_env_20261121` | None (construction only) |
| Stage-1 Grounded Bank (`pd_ev_guard`, `pd3_ev_guard`) | `../learnability/phase_d_protocol.md` | `final_bank.py`, `train_bank.sh` | `hard_questions_train` | Programmatic charts + dual-detector COCO presence/counts |
| Online Joint Proposer--Solver RL (5-family) | `joint_protocol.md` | `joint_proposer_solver.py`, `grounded_curriculum.py` | `joint_20261202` | Programmatic visual families + dual-detector COCO (`--zero_tool` = none) |
| High-Res Zero-COCO Grounded Curriculum V3 (`v3_learned`, `v3_unsup`) | `v3_protocol.md` | `v3_curriculum.py`, `v3_joint_train.py`, `qualify_v3_rocm.py` | `v3_20261216` | `1024x768` OpenImages + real DePlot charts + `160-DPI` diagrams (`--zero_tool` = none) |
| Unbiased Dr. GRPO Grounded Curriculum V4 & Two-Stage Consolidation (`GLC-V4`) | `v4_protocol.md` | `v3_joint_train.py` (`--curriculum_version v4`), `consolidate_v4.py`, `build_v3_eval.py`, `package_release.py` | `v4_20261217` | Full `404`-tensor hybrid LoRA + Double-Probe-gated Stage-1 $\oplus$ Stage-2 direct sum |

Shared pieces:
- `make_queue.py` puts every GPU step (scoring by both base models with `experiments/bias_diagnosis/replay.py`,
  Florence-2 rereads) into one `experiments/methods/common/workq.sh` queue. Use `--test` first: it runs the exact
  commands on 3 items.
- Scoring = the EvoLMM bank-path solver prompt with sampling (T=1, 8 samples with the image, 4 with a gray image),
  the same as the trainer used in stage B.
- `harm_probe.py`: 1,000 non-benchmark items (chart arithmetic, balanced yes/no, VQAv2 held-out) run with the
  evaluation prompt and decoding; measures the two side effects of training seen on the benchmarks (shorter reasoning,
  a yes shift). Its validation rule is in the docstring.
- `train_bank.sh` (the only place the trainer flags live) / `train_bank.sbatch` (Slurm wrapper): Solver training on a
  question bank. Harm controls: `--len_penalty_weight 0 --solver_prompt direct --max_new_tokens_solver 512
  --fix_kl_ref` (the released KL reference was the policy itself, so KL was 0).
- Helpers come from `../evidence_check.py`, `../hard_check.py` and `../clean_check.py` (stdlib only).

Order of work: build (CPU) -> GPU test -> full scoring -> rules / select (CPU) -> visual audit -> stage B training
(`train_bank.sh`, with the harm controls; harm probe on every checkpoint) -> frozen-protocol evaluation.
Rules are fixed in each protocol before results. Outcomes go to PROGRESS.md.
