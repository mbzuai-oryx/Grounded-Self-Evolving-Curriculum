# Grounded Curriculum V4 Protocol — Unbiased Multimodal Dr. GRPO + Input-Conditioned Visual Verification (17 Dec 2026)

All rules below are fixed **before** any V4 training run or evaluation result.

## Scientific Motivation & Diagnosis of V3
Grounded Curriculum V3 (`v3_learned` 3-seed mean `80.23 ± 0.30`, `s43 = 80.56`; `base_qwen35_brief = 72.24`, `-6.76`)
established two core results:
1. Adapting all `24` Gated-DeltaNet `linear_attn` layers + `visual.merger` (`404` LoRA tensors on Qwen3.5-9B) on
   `1024x768` OpenImages scenes + real Statista/Pew/OECD DePlot charts genuinely improved **direct visual perception**
   (`v3_learned_s43` gained `ChartQA +1.60`, `HallusionBench +2.21`, `MMStar +1.87`, `CV-Bench +1.54` at `2-5` median
   tokens, and `base_brief` dropped `-6.76`, refuting the prompt-style explanation).
2. However, V3 left `+0.6` to `+1.2` pp uncollected and held Qwen3-VL-8B below the probe gate due to four diagnosed
   code-level bottlenecks:
   - **`8x` short-answer gradient bias in `loss_norm = "v3"`:** Because `ce` already divides by `T`, scaling by
     `max(8, min(T, 96))/32` gave 2-token answers weight `0.125` on token 1 vs `0.0156` on 192-token reasoning chains,
     while `logits[:, offset:]` excluded the forced natural-opener tokens (`decision_bce = 0.0`). Consequently,
     `v3_learned_s43` reasoned on only `12%` of MMBench (`+1.38` vs `s42`'s `+3.01`) and `0%` of HallusionBench, and
     `s44` collapsed to `774` total cutoffs (`3%` MMBench reasoning, `79.96`).
   - **Spurious `%` formatting on real charts:** `_number("66.8%")` rewarded `"66.8%"` during training, causing `117`
     trailing `%` signs on ChartQA in `s42` (`-3.24` pts vs `s43`'s `2` `%` signs = `+1.60`).
   - **Instruction conflation & missing 1-word VQA:** Simple object-presence (`easy_exists`) shared `YESNO_INST`
     (`"Please answer yes or no."`) with counterfactual illusions (`visual_verify`), suppressing verification on
     HallusionBench, while `openimages_scene` lacked 1-word canonical noun VQA (`obj_ident`), reducing 1-word conciseness
     on A-OKVQA.
   - **Flat `-0.4` LOO tie on Qwen3-VL-8B:** Off-domain and image-unsupported proposals received identical `-0.4`
     penalties at `k_proposals = 2`.

## Pre-Registered V4 Design (`--curriculum_version v4`)
1. **Unbiased Dr. GRPO + Token-Mean KL (`--loss_norm dr_grpo`):**
   `pg_scale = min(T, 256) / 64.0` cancels `1/T` in `ce` up to `256` tokens (`1/64` weight per token across both 2-token
   and multi-step completions), paired with unscaled token-mean KL (`--kl_coef 0.03`).
2. **Bounded Input-Conditioned Reasoning Decision Loss (`--decision_bce 0.80`, `0.10` effective per 8-rollout group):**
   Applied on the natural visual opener (`"Looking at the image, "` / `"To find the answer, "`) only when mode comparison
   exceeds a clear margin (`mean(r_reas) - mean(r_dir) >= +0.12 -> y = 1`; `<= -0.08 -> y = 0`; else `None`).
   Short-phrase prompts (`text`, object-presence `PHRASE_INST`) and `REALWORLD_LETTER_INST` use `n_exp = 0`.
3. **Zero-Rebuild Grounded V4 Extensions & `%`-Sign Guard:**
   - Rejects spurious `%` in numeric chart answers when `gold` has no `%`.
   - Adds `top2_diff` and `bar_sum` on `real_chart`, and unambiguous 1-word `obj_ident` + `multi_obj_sum` on
     `1024x768` `openimages_scene`, using the **exact same overlap-audited image pools (`0` benchmark overlaps)** and
     keeping **frozen `HeldoutProbe` V3 (`probe_full` SHA `1e2dc145...`, `probe_unsup` SHA `4b5c8cf1...`) unchanged**.
4. **Differentiated Image-Conditioned Proposer Credit (`--k_proposals 3`, `--reas_gap_bonus 0.35`):**
   `malformed (-1.0) < off_domain (-0.40) < img_unsupported (-0.15) < zero_var (0.0) < active frontier + 0.35 * reas_gap`.
5. **Online Solver LoRA EMA (`--ema_decay 0.95`, `--ema_start_step 45`, `--total_steps 120`):**
   Smoothly averages Solver adapter weights over steps `45..120` into the **single declared endpoint (`step_00120`)**
   evaluated by `HeldoutProbe` V3 before any benchmark run.

## Pre-Registered Arms & Gates (`16` simultaneous 8-GCD runs, `T = 80` outer steps)
- **Pre-result step-budget amendment (17 Dec 2026, 09:30 local, recorded at Step 2 before any checkpoint or probe outcome):**
  Steps 1-2 with `--k_proposals 3 --max_eval_per_rank 3` measured `165-215s/step` (`6-12` active tasks/step, ~`2.5x` V3),
  which would require ~`7.5h` for `120` steps. Before any checkpoint or outcome exists, we cap `--max_eval_per_rank 2`
  (keeping `--k_proposals 3` for full 6-proposal/domain LOO variance) and set `--total_steps 80 --ema_start_step 30`
  (`~500+` active multi-GPU task updates, exceeding V3's `420` updates while finishing in ~`2.7h` on 16 nodes).
- **Qwen3.5-9B (`lr = 5e-5`, `max_new_tokens_solver = 384`):**
  - `v4_learned` (3 seeds: `42, 43, 44`): Full V4 method (learned image-conditioned Proposer + verified targets).
  - `v4_frozen` (3 seeds: `42, 43, 44`): Matched frozen-Proposer ablation (`--freeze_proposer`).
  - `v4_agree` (2 seeds: `42, 43`): Matched Solver majority-vote agreement ablation (`--solver_label agreement_final`).
  - `v4_unsup` (2 seeds: `42, 43`): Strict zero-tool purely programmatic V4 ablation (`--zero_tool`).
- **Qwen3-VL-8B (`lr = 7e-5`, `proposer_lr = 6e-5`, `max_new_tokens_solver = 384`):**
  - `v4q3_learned` (3 seeds: `42, 43, 44`), `v4q3_frozen` (2 seeds: `42, 43`), `v4q3_agree` (1 seed: `42`).
- **Mandatory Learnability Gate (unchanged from V3):**
  Evaluated on the unchanged `HeldoutProbe` V3 (`min_gain = 0.08`, `max_cut_increase = 0.05`). An evidence arm advances
  to the frozen 11-benchmark + 16k evaluation **if and only if** `>= 2/3` seeds (or `2/2` for 2-seed arms) have
  `passed == True` at `step_00080`. Agreement controls evaluate alongside passing evidence arms on the same backbone.

## Pre-Registered Two-Stage Block-Diagonal Consolidation (`GLC-V4`, 17 Dec 2026, 17:55 local — fixed before any consolidated run)
1. **Scientific Mechanism & Why Both Stages Must First Pass Their Own Gates:**
   Stage-1 grounded perception (`pd_ev_guard_s{42,43,44}`, `r = 16`, `256` `self_attn`+`mlp` tensors, `3/3 PASS` on
   `HeldoutProbe` Phase D) calibrates direct visual extraction on verified natural scenes and charts (`A-OKVQA`,
   `RealWorldQA`, `ChartQA`, `POPE`), whereas Stage-2 online joint Proposer-Solver RL (`v4_learned_s{42,43,44}`,
   `r = 32`, `404` tensors adding all `24` Gated-DeltaNet `linear_attn` layers + `visual.merger`, `3/3 PASS` on
   `HeldoutProbe` V3 at `+0.1104 ± 0.0065`) expands multi-step diagram, geometry, counterfactual, and visual-math
   reasoning (`MathVista`, `MMMU`, `MMStar`, `HallusionBench`, `MMBench`). Earlier `GLC` (15 Dec) was excluded under
   `AGENTS.md` because its Stage-2 static bank (`v2_ev_r32`) failed `HeldoutProbe` V2 (`0.040 < 0.08`). Here, **both**
   constituent stages independently pass their pre-registered learnability gates across **`3/3` seeds**.
2. **Exact Block-Diagonal LoRA Direct Sum (`r = 48`, `lora_alpha = 96`, scaling `alpha/r = 2.0`):**
   For each seed $s \in \{42, 43, 44\}$, we construct a single rank-$48$ PEFT adapter with zero cross-term interference:
   - Shared modules $m \in \mathcal{M}_{\text{shared}}$ (`self_attn`, `mlp`, `256` tensors):
     $\Delta W^{(s)}(m) = w_{\text{pd}}\,\Delta W^{(s)}_{\text{PD}}(m) + w_{\text{v4}}\,\Delta W^{(s)}_{\text{V4}}(m)$
     via $A = [\sqrt{w_{\text{pd}}} A_1;\, \sqrt{w_{\text{v4}}} A_2]$, $B = [\sqrt{w_{\text{pd}}} B_1,\, \sqrt{w_{\text{v4}}} B_2]$.
   - Stage-2-exclusive modules $m \in \mathcal{M}_{\text{excl}}$ (`24` `linear_attn` layers + `visual.merger`, `148` tensors):
     $\Delta W^{(s)}(m) = w_{\text{excl}}\,\Delta W^{(s)}_{\text{V4}}(m)$ via zero-padded block-diagonal embed.
3. **Held-Out Validation Selection & Mandatory Double-Probe Gate (Zero Benchmark Data):**
   - Four candidate weight tuples `(w_pd, w_v4, w_excl)` — `bal=(0.50, 0.55, 0.85)`, `v4lean=(0.45, 0.65, 0.90)`,
     `pdlean=(0.55, 0.50, 0.85)`, `fullv4excl=(0.50, 0.60, 1.00)` — are evaluated **solely** on the two frozen
     training-distribution probes (`HeldoutProbe` Phase D: `min_gain = 0.10, max_cut_increase = 0.05`;
     `HeldoutProbe` V3: `min_gain = 0.08, max_cut_increase = 0.05`).
   - **Double-Probe Admission Gate:** `glc_v4_learned` advances to benchmark evaluation **if and only if** at least
     `2/3` seeds pass **both** `HeldoutProbe` Phase D **and** `HeldoutProbe` V3 simultaneously. Among qualifying
     tuples, a **single** `(w_pd*, w_v4*, w_excl*)` is chosen strictly by maximizing mean worst-case dual-probe margin
     `mean_s(min(pd_gain - 0.10, v3_gain - 0.08) - 0.5 * max(0, v3_cut_inc))` before any benchmark item is run.
   - **Matched Controlled Ablations:** The exact same `(w_pd*, w_v4*, w_excl*)` is applied with zero tuning to
     `glc_v4_frozen_s{42,43,44}` (`pd_ev_guard_s{k} ⊕ v4_frozen_s{k}`) and `glc_v4_agree_s{42,43}`
     (`pd_agree_s{k} ⊕ v4_agree_s{k}`).

