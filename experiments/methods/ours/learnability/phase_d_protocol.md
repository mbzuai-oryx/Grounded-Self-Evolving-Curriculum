# Phase D Protocol — First Image-Conditioned Multimodal Trainer Test (2 Dec 2026)

## Scientific Question
Every earlier Phase B/C and Stage B3 run ran on a trainer whose `PolicyUpdater.step` dropped `pixel_values` and
image grid metadata and stripped EOS before retokenization (audit of 30 Nov 2026). Even under that defect, Phase B
`FREE-sum` seed 43 achieved `+0.78` avg11 (`p = 0.001`) while seed 44 gained `+2.3` to `+3.8` on six reasoning/MC
benchmarks and lost only via verbose paragraph drift on short-phrase benchmarks (ChartQA, A-OKVQA).

This pre-registered study tests the **repaired image-conditioned + EOS trainer** (`multimodal-sampled-tokens-v1`,
qualified at 9B on LUMI ROCm before launch) on `runs/medium_bank_20261126/bank.json` (3,433 zero-variance-filtered
program/tool-verified items) across three matched arms (1 node, 8 GCDs):

1. **`pd_ev_guard` (3 seeds: 42, 43, 44):** Verified evidence targets (`--solver_label final`), short-phrase format
   guard (`--phrase_max_words 12` on `answer_type == "text"` only; `letter`/`number`/`yesno` unrestricted).
2. **`pd_ev_free` (2 seeds: 42, 43):** Verified evidence targets (`--solver_label final`, `--phrase_max_words 0`),
   exact apples-to-apples re-run of `FREE-sum` isolating the 30 Nov multimodal+EOS fix vs the phrase guard.
3. **`pd_agree` (3 seeds: 42, 43, 44):** Exact matched majority-vote agreement control
   (`--solver_label agreement_final --phrase_max_words 12`), identical bank, prompts, multimodal+EOS Dr. GRPO updater,
   KL (`0.04`, fixed), LR (`3e-5`), and seeds — replacing only the verified target with Solver majority vote.

## Shared Settings
- Backbone: Qwen3.5-9B (`$QWEN35`), LoRA r=16, alpha=32 (`q,k,v,o,gate,up,down,mm_projector`), bf16.
- Training: 600 steps (save every 200; single declared endpoint = step 600), `--num_solver_samples 8`,
  `--max_new_tokens_solver 1024`, `--solver_prompt bank`, `--group_update`, `--loss_norm sum --loss_norm_const 64`,
  `--kl_coef 0.04 --kl_adapt_rate 0 --fix_kl_ref`, `--skip_zero_var`, `--lr 3e-5`, `--reason_cost 0`.
- Held-out probe: `runs/probe_20261202/spec.json` (300 fresh, pixel-disjoint training-distribution items:
  100 `chart_arith`, 50 `chart_second`, 50 `chart_compare`, 50 `photo_count`, 50 `photo_exists`).

## Fixed Gates (Set Before Any Run)
1. **Qualification gate:** `qualify_9b_rocm.py` must report `status: PASS` on LUMI ROCm before launching Phase D.
2. **Step-0 preflight gate:** Automatically enforced by `HeldoutProbe.preflight` (`chart_arith` headroom >= 0.10).
3. **Learnability gate (before any benchmark evaluation):** At step 600, `HeldoutProbe.finish` must pass
   (`chart_arith` greedy gain >= `+0.10`, overall cutoff increase <= `+0.05`) in at least 2 of 3 seeds of `pd_ev_guard`
   (or both seeds of `pd_ev_free`). No benchmark evaluation runs for an evidence arm that fails learnability.
4. **Benchmark success criterion (if learnability passes):** Evaluate all seeds of the passing evidence arm(s) AND
   matched `pd_agree` seeds under the frozen 11-benchmark + 16k re-run protocol (`score_final.py`, `paired_test.py`).
   - Success over base: significant paired gain (`p < 0.05`) on avg11 in >= 2/3 seeds (mean ± SD reported).
   - Evidence vs Agreement contrast: `pd_ev_guard - pd_agree` positive on avg11 (paired test + per-benchmark report).
   - No cherry-picking of checkpoints; step 600 is the sole declared endpoint.
