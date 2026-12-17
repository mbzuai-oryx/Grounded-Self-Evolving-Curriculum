# Learnability test: can our trainer learn at all? (26 Nov 2026, written before any result)

## Missing evidence
Every training run in this project used the same settings, inherited from EvoLMM: LoRA (rank 16) at lr 1e-6, with one
AdamW step per sample. That includes EvoLMM itself, C7/C8, Stage B, adaptive Stages 1/1b/1c and the competitors'
recipes. The papers that use lr 1e-6 (MM-Zero, "No Labels No Problem") fine-tune the full model; LoRA usually needs
about ten times the full-model learning rate.

Stage 1 shows the consequence on its own training questions (iter_log, free samples, steps 1-250 -> 1251-2000):
- Overall accuracy was flat at about .86 in all six runs.
- chart_arith answered directly stayed at about .70, although reasoning gets about .92 on the same items.
- The LoRA update is tiny (mean ||B A|| x alpha/r about .07 per matrix after 2,000 steps).
- Adam moves each parameter by at most about lr per step: 16,000 steps x 1e-6 = .016, even if every step agreed.

So no null result so far separates a weak idea from a trainer that cannot learn. This test checks the trainer first,
on its own training distribution, before any benchmark evaluation.

## Design (one variable: lr; everything else is the Stage 1 recipe)
- Recipe: the Stage 1 ADA flags exactly (bank runs/adaptive_bank_20261123b/bank.json, final labels,
  --solver_prompt bank --num_solver_samples 8 --max_new_tokens_solver 1024 --len_penalty_weight 0 --fix_kl_ref
  --forced_reason 4 --reason_cost 0.1). train.py 4d479e4e, unchanged. 600 steps, checkpoints at 300 and 600.
- Arms (one standard-g node, 8 runs):
  - ADA lr 1e-5: seeds 42, 43
  - ADA lr 3e-5: seeds 42, 43
  - ADA lr 1e-4: seed 42 (instability probe, descriptive)
  - FREE lr 3e-5 (--forced_reason 0): seeds 42, 43 (does exploration of the reasoning route matter?)
  - ADA lr 3e-5 --kl_target 0.1: seed 42 (is the adaptive KL anchor what blocks learning? descriptive)
- Reference lr 1e-6: the existing Stage 1 runs ada_s42/43 and free_s42/43 over the same windows (same recipe and seeds).
- About 600 bank questions are drawn per run from 9,671, so most training questions are new when they are seen.
  The training-log accuracy of free samples is therefore close to held-out accuracy.

## Gate (mean of seeds 42/43; W1 = steps 1-100, W3 = steps 401-600; free = non-forced samples)
- L1 (learns): chart_arith free accuracy W3 - W1 >= +0.10.
- L2 (no harm): photo_exists free accuracy W3 >= .95, AND overall free accuracy W3 >= W1 - .02.
- L3 (stable): all runs reach step 600 with no NaN or traceback.
- An arm passes if L1, L2 and L3 all hold. The lr 1e-6 reference is computed the same way and should fail L1.

## Decision
- If an arm passes: run the full method at the smallest passing lr (2,000 steps, seeds 42-44, plus the matching FREE
  control). Evaluate it on the benchmarks with the paired preview first, then the 16k re-run for the verdict
  endpoints only.
- If none passes, even at 1e-4 or with the looser KL: the trainer has another defect. Stop and debug it (gradient
  flow, KL term, advantage scale); no benchmark evaluation.

## Cost
One exclusive standard-g node for about 7 h (600 steps), about 56 GCD-h billed.

## 26 Nov ~23:10: queue delay; descriptive early read added (before any result)
- standard-g 24048674 still PENDING (Priority) after ~8 h. The gate above stays on that job, unchanged.
- Added dev-g 24056849 (1 node, 3 h): the same 8 runs, renamed early_lr_* (spec early_lr_q35.txt 3e26f04e). The 3 h
  limit stops them at about step 270, with no step-300 checkpoint. Their logs give a descriptive early read only
  (free accuracy by kind, steps 1-100 vs 151-270). They never decide the gate. ~24 GCD-h.

## 26 Nov ~23:50: code versions (before any result)
- train.py on LUMI is now 296372d3: it adds the opt-in --reason_prefix flag; the default path behaves the same. The
  pending standard-g 24048674 will run 296372d3 (logged in launches.txt). The early_lr runs loaded 4d479e4e (kept in
  runs/adaptive_smoke_20261123/train.py.4d479e4e).
- Fix tests (runs/fix_tests_20261126; dev-g after early_lr): T1/T2 batched vs one-at-a-time agreement, rule fixed
  here: per-answer credit agreement >= 99.5% AND accuracy difference <= 0.5 points on the same rows vs the stored
  one-at-a-time answers; T3 batched 16k re-run vs stored 16k answers (same rule); T4 6-step smoke of the fixed recipe
  (natural opener "Looking at the", medium bank d01d1e1b, lr 3e-5, reason_cost 0).

## Phase B design (fixed 26 Nov ~23:55, before any lr or smoke result)
- Fixed recipe (every audit item addressed): medium bank (runs/medium_bank_20261126/bank.json); forced 4/8 samples
  start with the base's own opener "Looking at the" (--reason_prefix Looking+at+the); --reason_cost 0 (reward =
  correctness only); --fix_kl_ref; --len_penalty_weight 0; max_new_tokens_solver 1024; LoRA r16.
- lr: the smallest of {1e-5, 3e-5} whose early read (dev-g 24056849; steps 151-end vs 1-100) shows chart_arith free
  accuracy up >= .10 with photo_exists >= .95; else 3e-5. KL target .02 unless the kl_target .1 arm alone learns, then .1.
  This picks a setting for the design; the formal lr gate (24048674) is still reported when it finishes.
- Arms (one standard-g node, 8 runs, 1,500 steps, checkpoints every 500; the endpoint is fixed at step 1,500):
  ADA-fixed s42/43/44; FREE-fixed (--forced_reason 0) s42/43/44; ADA with the old opener "Let me think step by step."
  s42/43 (isolates the opener).
- Learnability gate before any benchmark run (standing rule): the same L1/L2 on W1 = steps 1-100 vs steps 1,301-1,500.
  An arm that fails is not evaluated on the benchmarks.
- Benchmark evaluation: the frozen protocol (score_final.py, 16k re-run, paired_test.py). Batched generation is used
  only if T1-T3 pass, and then base_qwen35 is regenerated batched too, so every endpoint in a comparison is generated
  the same way. The paired preview comes first.
- Success (the user's goal): ADA-fixed gain over base > 0 with paired p < .05 in >= 2 of 3 seeds. Reported: ADA vs FREE,
  ADA vs old-opener ADA, size vs the hoped +2-3.
- Cost: ~1 exclusive node x ~17-20 h (~140-160 GCD-h) + evaluation.

## 27 Nov ~00:20: resume fixed (needed: standard-g starves us, dev-g caps jobs at 3 h)
- Fair share: project effective usage .0011 vs share .00019 (about 6x over), so 24048674 sits at priority 379.
- The released resume path had 4 silent defects:
  - keep_all_checkpoints returned before the resume dir was set, so optimizer/KL/RNG state was never restored;
  - the loaded adapter was wrapped in a second PeftModel;
  - PeftModel.from_pretrained loads adapters frozen;
  - torch.load (weights_only default) could reject the saved Python RNG state, and the error was printed and ignored.
- Fixed in train.py 9ad5f80c:
  - adapters are built exactly as in a fresh run and filled with the saved tensors, checked by exact equality;
  - the state is loaded with weights_only=False and fails closed;
  - the resume dir is set.
- train_bank.sh b850eb4a adds opt-in RESUME=1; the default stays --fresh_only. Default fresh runs are unchanged, so
  24048674 (if it starts) runs 9ad5f80c with identical behaviour.
- Test T4 (runs/fix_tests_20261126/smoke_resume.sh e72c4e54): 6 fresh steps, then RESUME=1 to 12. Pass: exact-restore
  and state-loaded lines, iter_log steps 1-12 with no gap, step-12 adapter differs from step 6, forced completions
  start with "Looking at the".

## 27 Nov ~02:40: early read result (descriptive; dev-g 24056849 hit its 3 h limit)
Free (non-forced) accuracy, steps 1-100 -> 151-end. ADA arms reached steps 258-287; FREE 3e-5 reached 600.

| arm (old bank, reason_cost .1) | chart_arith | photo_exists | all |
|---|---|---|---|
| ADA 1e-5 s42 / s43 | .659->.761 / .633->.633 | .963 / .992 | .833->.863 / .853->.878 |
| ADA 3e-5 s42 / s43 | .636->.670 / .617->.607 | .944 / .993 | .838->.838 / .853->.851 |
| ADA 1e-4 s42 | .477->.598 | .800 | .777->.711 |
| FREE 3e-5 s42 / s43 | .580->.569 / .625->.558 | .960 / .943 | .845->.797 / .838->.812 |
| ADA 3e-5 kl .1 s42 | .477->.621 | .887 | .807->.792 |

- chart_arith windows hold only 11-22 questions, so single-window kind numbers are noisy.
- Rule applied: no lr in {1e-5, 3e-5} shows chart_arith +.10 on both seeds (1e-5: +.10 / .00), so lr = 3e-5. The
  kl .1 arm fails photo_exists (.887), so KL target .02.
- Paired read (same seed = same question order as the lr 1e-6 Stage 1 runs, checked; scratchpad paired_early.py):
  free accuracy minus the lr 1e-6 run on the same questions.
  - FREE 3e-5: s42 -.009 (1-100) -> -.065 (451-600); s43 -.012 -> -.062.
  - Mean generated tokens: 14 -> 4.6.
  - ADA 1e-4: -.12 by steps 151-300.
- What happened: the lr 1e-6 runs answer chart and count questions by reasoning ("We are given...", "From the bar
  chart...", "Let's count..."); at 3e-5 the model drops that and answers with a bare letter.
  - Most old-bank groups are all-correct. There the only non-zero advantage is -reason_cost on reasoned samples, so
    the update pushes against reasoning.
  - Direct-only accuracy also fell .825 -> .799 (about 140 questions; within noise).
  - So the trainer now moves the model in 600 steps, but reason_cost .1 moved it the wrong way. Phase B already uses
    reason_cost 0 and the medium bank.

## 27 Nov ~02:50: Phase B amendment (fixed before any Phase B run or smoke result)
1. Loss normalization arms (train.py --loss_norm sum, opt-in; default unchanged).
   - The released loss is advantage x token-MEAN CE. Each token of a T-token sample gets weight 1/T, so the opener of
     a correct 150-token reasoned answer gets ~1/150 of the push a 1-token direct answer gets. Stage 1b tried to fix
     only the first token, at the non-learning lr.
   - Dr. GRPO (arXiv 2503.20783) uses the token SUM divided by a constant, i.e. the plain policy gradient of
     log p(sequence). Constant 64, fixed now; under Adam a constant scale cancels except through clipping (1.0) and
     eps.
   - Per-sample pre-clip grad norms are now logged (solver_grad_norms) and the clipped fraction is reported.
   - Added arms: ADA-sum s42/43/44 and FREE-sum s42/43/44, same recipe otherwise. Same learnability gate.
   - Success for each candidate: gain > 0 with p < .05 in >= 2 of 3 seeds. Both candidates and all arms are reported.
2. Dev-g execution (standard-g starves us):
   - 2 nodes, 14 runs + 1 smoke line, train_bank_node.sbatch (now allows K nodes).
   - Every run uses --resume from its first job (train_bank.sh 485387b4: run_in_container clears the environment, so
     RESUME must be in the spec line). A fresh directory starts fresh; names are new.
   - --stop_after_s 9900 (train.py): a complete checkpoint, then exit before the 3 h limit, so a resumed run loses at
     most one step. Checkpoints every 500 and the step-1,500 endpoint are unchanged.
   - Later jobs drop runs that reached 1,500.
3. Checks in the first job, about 15 min after start; cancel at once if any fails:
   - all lines log steps on distinct GCDs across both nodes;
   - sum arms give finite losses and log grad norms;
   - smoke line pbsm_stop (ADA, --stop_after_s 540) prints [StopAfter], leaves a complete checkpoint and exits 0.
   - Resume itself is covered by T4. Every resumed run must print the exact-restore and state lines at the right step,
     checked within minutes of each later job.
4. A descriptive read at step 500 is allowed; it changes no gate.
5. Cost: 2 nodes x ~3 h for the first jobs. FREE arms need ~7.5 h, ADA arms ~16 h, so later jobs shrink to 1 node.
   About 260 GCD-h in total, plus evaluation.

## 27 Nov ~03:45: Phase B amendment 2 (job 1 cancelled after 18 min; no learning result had been read)
- Launch checks passed: 15 lines on 2 nodes, grad norms finite, [StopAfter] at 560 s with a complete step-2
  checkpoint.
- They also showed a defect in the released update rule. It takes one AdamW step per SAMPLE, each clipped to norm 1.
  - Per-sample pre-clip norms: FREE mean-loss median 22-121, 80-92% clipped; ADA 0.2-6.7; sum arms ~0.3-0.5,
    23-39% clipped.
  - Clipping erases the advantage size: a wrong answer at -0.875 and a right one at +0.125 push equally hard. So the
    group-mean baseline no longer cancels, and the update reinforces whatever most samples did.
  - In FREE that is answering directly (free reasoning ~8%). This matches the early read: reasoning dropped and
    accuracy fell.
- Fix (train.py 9586489e, --group_update, opt-in): accumulate the group's gradients (each loss / 8) and take ONE
  clipped step per question, as in GRPO.
- Feasibility: steps per run fall 8x, so lr x Adam steps over 1,500 steps is .045 at 3e-5 and .15 at 1e-4. The early
  read's 600 per-sample steps at 3e-5 was .144, and it clearly moved the model. So the main lr is 1e-4, with 3e-5
  kept as a hedge.
- Runs (16 = 2 nodes; recipe otherwise as fixed: medium bank, reason_cost 0, "Looking at the", KL .02, 1,500 steps,
  checkpoints every 500, --resume, --stop_after_s 9900):
  - pbg_ada, pbg_free, pbg_adasum, pbg_freesum: group update, lr 1e-4, s42/43/44;
  - pbg_adasum3e5, pbg_freesum3e5: lr 3e-5, s42;
  - pbr_ada s42/43: the released per-sample update (the cancelled pb_ada recipe), as the reference for the fix.
- The old-opener arms are dropped (lower priority, no capacity). The cancelled pb_* folders are kept in
  _aborted_20261127.
- Gate and success rule unchanged. Each of the 4 main lr 1e-4 cells is a candidate: >= 2 of 3 seeds significant.
  All cells are reported, with the number of candidates stated.
- Checks ~15 min after start: every line logs steps; in group mode exactly one grad norm per step (7 None + 1
  value), finite; resumed lines restore exactly.

## 27 Nov ~04:00: fix tests (dev-g 24061436, 1 node, ~1.3 h)
- T4 resume PASS:
  - both adapters "restored exactly" (256 tensors each) and the trainer state loaded;
  - iter_log steps 1-12 with no gap; the step-12 adapter differs from step 6 (md5);
  - forced completions start with "Looking at the".
- T2 one-at-a-time PASS: 258/258 texts identical to the stored base answers (eval_peft 252b74be is deterministic).
- T1 batch 8 FAIL by the fixed rule:
  - credit agreement 99.22% (< 99.5) and accuracy +0.77 (> 0.5);
  - 12 of 258 texts differ, 2 credits flip, both toward right.
- T3 batched 16k re-run FAIL: agreement 84.85%, accuracy -9.09 on 33 answers; long batched outputs drift.
- So batched generation is NOT used. All evaluation stays one-at-a-time (the frozen protocol).

## 27 Nov ~05:15: Phase B amendment 3 (job 24062641 cancelled after 64 min, ~2.1 node-h)
- Descriptive read at steps ~90-160, all 16 runs:
  - free reasoning fell to ~0 and paired training accuracy drifted -.03 to -.11, also with the group update;
  - the one exception was adasum 3e-5 (reasoning .12 -> .34, paired +.11 in steps 76-100).
- Reward check (scratchpad reason_value.py): on medium-bank questions reasoning IS rewarded.
  - chart_arith: reasoned .99-1.00 vs direct .41-.48; within a question +.57.
  - chart_second: +.10.
  - photo_exists: -.12 to -.21.
  So the reward was not the problem.
- Cause: the released adaptive KL controller.
  - It multiplies beta by exp(0.1 x (KL - .02)/.02) after EVERY sample, so a KL of 0.3 gives x4 per sample. Beta
    bangs between ~1e-5 and its cap of 100 and sat at 100 most of the time in the 1e-4 runs.
  - At beta 100, 100 x KL swamps advantage x CE (grad norms 90-2,500). The reward signal is ignored and the policy
    thrashes.
  - It was harmless before only because lr 1e-6 moved nothing.
- Fixes:
  - Fixed beta: --kl_adapt_rate 0 --kl_coef 0.04 (the GRPO value). Flags only.
  - --skip_zero_var (train.py 309745ce; DAPO dynamic sampling; AGENTS.md rule): no solver update for questions whose 8
    samples all got the same reward.
  - Group update and sum loss as in amendment 2.
- Runs (16, 2 nodes; recipe otherwise unchanged: medium bank, reason_cost 0, "Looking at the", 1,500 steps,
  checkpoints every 500, --resume, --stop_after_s 9900):
  - PRIMARY: pbk_adasum and pbk_freesum, lr 3e-5, beta .04, s42/43/44.
  - Secondary:
    - pbk_adasum1e4 s42/43 and pbk_freesum1e4 s42 (lr 1e-4);
    - pbk_adasum_b0 s42/43 and pbk_freesum_b0 s42 (beta 0);
    - pbk_adasum_b01 s42 (beta .01);
    - pbk_ada s42/43 and pbk_free s42 (mean loss).
- Gate and success rule unchanged, applied to the two primary cells; secondary cells are reported as such.
- Feasibility: in the cancelled job, 3e-5 group runs reached KL ~.25 within 15 steps and adasum 3e-5 raised reasoning
  within 100 steps, so 3e-5 can move the targeted behaviour. Skipped questions cost only generation, so more steps
  fit per hour.

## 27 Nov ~06:50: learning read and benchmark probe (fixed before any benchmark output)
- Descriptive read at steps 150-350 (dev-g 24063463): every arm now LEARNS its own training data. This is the first
  time in the project.
  - Paired free accuracy vs the lr 1e-6 runs on the same questions: +.06 to +.21 by steps 151-200 (FREE-sum up to
    +.15 at 301-350).
  - chart_arith: +.4 to +.7.
  - photo_exists: .93-1.00.
  - Free reasoning: .1 -> .3-.8 (beta 0 and lr 1e-4 runs reason most).
  - 67-80% of questions are skipped as zero-variance.
  - Caveat: bank questions were selected for mixed outcomes in those same reference runs, so part of the early
    paired gain is selection. The formal gate (W1 vs W3, unpaired) is not affected.
- The standing rule allows benchmark evaluation of a run whose log shows learning. Descriptive probe, not the verdict:
  - pbk_freesum s42/43/44 at step 500, shards 0-2 of 32 of the eleven benchmarks (~2.6k answers per endpoint);
  - eval_peft one-at-a-time, greedy, direct prompts, every cap 2,048;
  - an answer unfinished at 2,048 counts as wrong. That is a lower bound for the trained model: base keeps its 16k
    credit, and the number of unfinished answers is reported.
  - Score: per-answer credit with score_final's final-answer reading, paired against base_qwen35's final credits on
    the same requests; per-benchmark and macro average.
- Runs on the last node of the next dev-g job (train_eval_combo.sbatch: 2 training nodes + 1 evaluation node).
- The verdict stays the full protocol at step 1,500.

## 27 Nov ~07:50: job 4 checks, repair: empty completion
- Job 4 (dev-g 24064973, 3 nodes): both halves work.
  - Training: all 16 runs resumed with "restored exactly".
  - Probe: 8 workers claimed units at about 200 answers per 2 min each.
- Crash: pbk_free_s42 (secondary, mean loss) stopped after step 505 in job 3. One sampled completion was empty, so it
  had no label token and `valid_mask[0].nonzero()[0, 0]` raised IndexError (train.py line 787). It resumed in job 4
  and passed step 506, because generation is not bit-identical across resumes.
  - No run was silently corrupted. Every pbk run uses solver_label final, so an empty completion always crashed there
    before its NaN loss (CE over zero tokens) could reach backward. All logged grad norms are finite.
- Repair, train.py d204b13a (md5): an empty completion contributes no loss and no backward pass. In a group the
  optimizer step still runs after the last sample. Only the case that used to crash changes.
  - Test T5 (runs/fix_tests_20261126/t5_empty.{py,sh,sbatch}, small-g, 1 GCD, exact pbk_freesum flags) checks:
    group [a, '', b] (finite, moves); same pre-clip norm as [a, b]; all-empty group (no change); ungrouped empty
    (no change); empty last in group (step still runs).
  - Until T5 passes, LUMI keeps train.py 309745ce, so job 5 runs the known code. Launch tags record the hash.
- Resume note: the released auto-resume uses the SECOND-newest checkpoint and deletes the newer one. For example,
  pbk_freesum1e4_s42 stopped at 513 and restarted from 500, so steps 501-513 were re-run. The iter_log keeps both
  copies.
  - Every read (pb_learn and the formal gate) keeps the LAST row per step, which is the history the model actually
    has.
  - Cost: a few re-run steps per job.
- Learning read at steps 353-929 (250-step windows, last row per step):
  - Primary FREE-sum s42/43/44 stay ahead of the lr 1e-6 reference: d +.08 to +.15; chart_arith +.34 to +.49.
  - The mean-loss control pbk_free_s42 collapsed after step 500: free reasoning .00, 1 token, d +.00. This is the
    token-mean failure the sum loss removes.
  - KL per token (last 20 steps) reaches 3.0-3.4 in two runs (pbk_adasum_s43, pbk_freesum_s44). Watch it.

## 27 Nov ~08:05 EET: step-500 benchmark probe, result (descriptive; not the verdict)
- Complete shards only: s43 shards 0-2 (2,610 answers), s44 shards 0-1 (1,740), s42 shard 1 (870). The other three
  units ran past job 4's evaluation budget. A unit takes ~2 h on one GCD, not the ~10 min estimated, because the
  trained model writes long answers on some benchmarks.
- Scores: runs/probe_20261127/scores/{s42,s43,s44}{,_fin}.json (probe_score.py; `_fin` = --finished_only).
- Macro difference vs base (95% paired bootstrap):

  | | s43 | s44 | s42 |
  |---|---|---|---|
  | unfinished at 2,048 = wrong (lower bound) | -0.89 [-2.27, +0.45] | -0.55 [-2.22, +1.10] | -0.59 [-3.18, +2.09] |
  | unfinished dropped from both sides | +0.68 [-0.51, +1.89] | +1.16 [-0.29, +2.66] | -0.21 [-2.60, +2.37] |
  | unfinished answers | 45 | 27 | 5 |
  | base credit on the dropped items | 46.7 | 48.1 | 40.0 |

  - Unfinished answers sit mostly in MMMU (18/84, 12/56, 3/28; mean 670-760 tokens) and MMStar (11, 6, 1). On those
    two, the lower bound costs -10.7 / -7.1 / -3.6 and -2.1 / -2.1 / -6.4 points.
  - The dropped items are hard (base 40-48%), so the second row is biased upward. The truth lies between the rows.
- Per benchmark, lower bound, s43 / s44 / s42:
  - AI2D: +2.4 / +2.1 / -2.1
  - POPE: +2.5 / +0.9 / -4.3
  - CVBench: +0.0 / +3.0 / +7.3
  - HallusionBench: -2.3 / 0.0 / -3.4
- Reading: at step 500 nothing differs significantly from base, and the effect is within about +/-1 point. The trained
  model now reasons on MMMU, MathVista, MMStar, AI2D and MMBench (150-760 tokens), where base answered directly.
  This is not a working method yet.
- Engineering note for the verdict: under greedy one-at-a-time decoding, a uniform 2,048 cap plus a 16k re-run of
  the answers unfinished at 2,048 gives the same final answers as the frozen per-benchmark caps plus 16k re-runs.
  An answer finished at a smaller cap is identical at 2,048, and an answer cut at a smaller cap is re-run anyway.
  - So probe outputs are valid stage-1 answers for their shards.
  - Full-protocol cost: ~2 GCD-h per shard, so ~64 GCD-h per endpoint before the 16k re-runs.
- Job 5 (chain_pb5, 9d19f54e): 2 training nodes plus 1 evaluation node.
  - The evaluation node finishes the 3 cut-off step-500 units (they resume from their partial files).
  - It also probes, at step 500 and shards 0-2, the two FREE runs that reason most: pbk_freesum_b0_s42 (beta 0) and
    pbk_freesum1e4_s42 (lr 1e-4). This asks whether more learned reasoning transfers better.
  - Descriptive, for choosing the next recipe if the primary fails.

## 27 Nov ~08:45 EET: T5 PASS; repair deployed
- The empty-completion crash is not rare. In job 4 it also stopped pbk_freesum1e4_s42 at step ~779 (no stop
  checkpoint, so it restarts from 500 and loses 278 steps), and it stopped pbk_free_s42 again at 857. Both are
  secondary arms.
- T5 ran on the idle eighth GCD of job 5's evaluation node (overlapping step 24066946.2, ~1 min after load; the
  small-g copy 24065035 was cancelled unstarted). Output: runs/fix_tests_20261126/t5_overlap.out.
  - C1: group [a, '', b] finite, moves; the empty sample's loss is 0 and it has no norm.
  - C2: identical pre-clip norm to [a, b] (0.29435 both) and parameter difference 0.0.
  - C3, C4: no change.
  - C5: the step still runs with the empty sample last.
  - **T5 PASS.**
- train.py d204b13a is deployed on LUMI from ~08:45 EET. Processes already running in job 5 keep 309745ce, so the two
  restarted arms can still crash in job 5. From job 6 every launch uses d204b13a (launch tags record it).
- Why no loss is consistent: the trainer's labels are the completion text without the end-of-sequence token, so no
  sample is ever trained on its stop decision. An empty completion would hold only that token.

## 27 Nov ~09:00 EET: full protocol at step 1,500 for the FREE-sum primary (fixed before any step-1,500 output)
- Endpoints: pbk_freesum_s42/s43/s44 at step_01500.
- Stage 1: queue runs/full_20261127/queue (96 units = 32 shards x 3 seeds, interleaved by shard).
  - eval_peft one-at-a-time, greedy, direct prompts, uniform cap 2,048.
  - Each unit waits for its SAVE_OK (eval_when_ready.sh 0a7c263b).
- Stage 2: a 16k re-run (--redo_cutoff) of every answer unfinished at 2,048. This equals the frozen per-benchmark caps
  plus 16k, under greedy decoding (see the probe section).
- Score: score_final final-answer rule; paired_test.py vs base_qwen35 per seed.
  - Success, unchanged: gain > 0 with p < .05 in at least 2 of 3 seeds.
  - The ADA-sum primary follows when it reaches 1,500.
- Learnability first: the formal gate (W1 = steps 1-100 vs W3 = 1,301-1,500, last row per step) is computed from
  the training logs before any benchmark score is read.
  - A run that fails the gate gets no benchmark verdict: its scores are reported as "did not learn".
  - Evaluation starts as soon as the checkpoint exists only to save wall time.
- Compute: from job 6, chain_pb5_v2 (e7db04b4) adds 2 evaluation nodes when specs/next_eval.txt asks for them.
  train_eval_combo.sbatch 94194b22 takes the eval node count E (default 1).
  - ~2 GCD-h per unit, so ~22 units per 3 h job on 2 eval nodes, and stage 1 needs ~4-5 jobs.
- gate.py (79f1c904) implements the gate above. Read at ~09:10 EET; PARTIAL, descriptive (W3 = each run's last 200
  steps):
  - pbk_freesum: L1 +.183, L2 holds (photo_exists .991, overall .877 -> .905). s42 is at step 1,464.
  - pbk_adasum: L1 +.110, L2 holds.
  - Secondary arms:
    - pbk_adasum_b01: L1 +.205, L2 holds.
    - pbk_freesum_b0: L1 +.131, L2 holds.
    - pbk_ada (mean loss): L1 +.351, L2 holds.
    - pbk_adasum1e4: L1 +.092.
    - pbk_freesum1e4: L1 +.022 (W1 was already .97).
    - pbk_free: L1 -.037 (collapsed).
    - pbk_adasum_b0: s43 COLLAPSED (overall .922 -> .619, photo_exists .69), so the arm fails L2. With beta 0
      nothing holds the policy near the base. This supports a nonzero KL.
  - Training chart_arith free accuracy reaches 1.000 in most arms: the bank's learnable part is saturated.

## 27 Nov ~09:20 EET: resume rollback is larger than noted; correction to the ~09:10 read
- The released auto-resume restarts from the second-newest checkpoint and deletes the newer one. This discards up to
  a whole job of steps at every resume.
  - pbk_freesum_s42 reached step 1,464 in job 4 (stop checkpoint saved); job 5 restarted it from 1,000.
  - Earlier, job 4 restarted it from 500 after it reached 929.
  - Every run lost its steps past the last multiple of 500 at each resume.
- Repair: train.py 2b88f25c adds an opt-in --resume_latest (the newest complete checkpoint; saves are atomic, so the
  released guard is not needed). train_bank.sh (d3ec4c2c) passes it when resuming.
  - Test T6 (runs/fix_tests_20261126/t6_resume.sh) is running on job 5's idle GCD.
  - Deployed only if T6 passes.
- Reader fix: iter_log rows past a run's last-written step come from the discarded segment. gate.py (d86fa25c) and
  pb_learn now drop them; finished runs are unaffected.
- CORRECTION to the ~09:10 read: the pbk_adasum_b0_s43 collapse (overall .92 -> .62) happened on the discarded
  segment (job 4, steps 500-918).
  - It is a real observation of that trajectory, but the current re-run from 500 shows no collapse so far.
  - Corrected partial read (descriptive): pbk_freesum L1 +.176, L2 holds (overall .877 -> .918). pbk_adasum L1 +.108,
    L2 holds. pbk_adasum_b0 L1 +.058 (overall .906 -> .912).
- **T6 PASS** (~09:20 EET, overlap step 24066946.3; output runs/fix_tests_20261126/t6_overlap.out):
  - fresh 10 steps left step_00004 and step_00008;
  - the --resume_latest run used step_00008 ("restored exactly" for both adapters, "Loaded trainer state");
  - iter_log rows were 1-10 then 9-12; step_00012 was saved.
  - Deployed on LUMI at 09:20 EET: train.py 2b88f25c, train_bank.sh d3ec4c2c. Job 6 onward resumes from the newest
    checkpoint.

## 27 Nov ~11:30 EET: formal gate for FREE-sum; job 6 is the first 4-node combo; step-500 probes complete
- **Formal gate, pbk_freesum (all three seeds at step 1,500; gate.py d86fa25c; read before any step-1,500 benchmark
  answer): PASS.**
  - L1: chart_arith free accuracy W1 -> W3 is .847 -> 1.000 / .819 -> 1.000 / .781 -> 1.000; mean +.184 (bar +.10).
  - L2: photo_exists W3 .995 (bar .95); overall .877 -> .904 (bar: no more than .02 lower).
  - The full-protocol evaluation of these three checkpoints therefore goes ahead as fixed above.
  - pbk_freesum_b0_s42 (secondary, 1 seed) also passes at 1,500: L1 +.131, L2 .977 / .876 -> .939. It is not part of
    the fixed evaluation plan.
- Partial reads (descriptive; W3 = each run's last 200 steps):
  - pbk_adasum (steps 910-936): L1 +.110, L2 holds.
  - pbk_adasum1e4: L1 +.104.
  - pbk_adasum_b01: L1 +.205.
  - pbk_ada: L1 +.348.
  - pbk_adasum_b0: L1 +.042, L2 fails. s43 photo_exists has fallen to .847 at steps 967-1,166 on the re-run, and s42
    overall to .802. Without the KL term the model drifts on the training data too.
- Job 6 = dev-g 24070100 (2 training + 2 evaluation nodes, train_eval_combo 94194b22 E=2), started 11:20 EET.
  - All 12 remaining runs launched with train.py 2b88f25c and resumed from their NEWEST checkpoint (for example
    adasum_s42 from 903, adasum1e4_s42 from 929, adasum_b0_s43 from 1,150; "restored exactly" for both adapters).
  - pbk_free_s42 and pbk_freesum1e4_s42 restarted from 500: their newer steps were lost to the old rollback and crash.
  - 16 evaluation workers claimed full-protocol units; the first units passed SAVE_OK and are generating.
  - specs/next_eval.txt was re-written for job 7 (2 evaluation nodes).
- **Step-500 probes complete** (shards 0-2, 2,610 requests; probe_score.py; descriptive, not the verdict):

  | run (step 500) | lower bound (unfinished = wrong) | finished only | unfinished |
  |---|---|---|---|
  | pbk_freesum_s42 | -0.47 [-1.84, .87] | +0.52 [-0.77, 1.81] | 27 |
  | pbk_freesum_s43 | -0.89 [-2.27, .45] | +0.68 [-0.51, 1.89] | 45 |
  | pbk_freesum_s44 | -0.21 [-1.59, 1.12] | +1.44 [.26, 2.60], p .02 | 43 |
  | pbk_freesum_b0_s42 (partial shards, 2,345) | -10.94 | -9.63 | 27 |
  | pbk_freesum1e4_s42 (partial shards, 2,380) | -5.82 | -4.48 | 26 |

  - FREE-sum: all three seeds gain on POPE (+2.1 to +2.5) and most gain on MMBench, AI2D and CVBench. MMMU loses in the
    lower bound because the model now reasons ~700 tokens there and 13-18 of 84 answers are cut at 2,048. The 16k
    re-run decides those items; the true value lies between the two columns.
  - beta 0 and lr 1e-4 (step 500) are harmed by STYLE: on short-answer benchmarks they answer in full sentences
    ("The object in the middle is a kitchen island. It's a common feature...") instead of a word, so A-OKVQA falls
    to 21-26 (base 62) and, for beta 0, ChartQA to 37 (base 89) under the frozen scorer. Neither arm is a candidate;
    this supports a nonzero KL and lr 3e-5.
  - Scores: runs/probe_20261127/scores/{s42,s43,s44,b0_s42,1e4_s42}{,_fin}.json.
- **Formal lr gate (standard-g 24048674, old recipe, train.py 296372d3; ran 7.1 h, ended 06:04 EET, ~57 GCD-h): no
  arm passes** (mean of seeds; W1 steps 1-100 -> W3 401-600; free samples):
  - lr_ada_1e5: chart_arith .646 -> .608, overall .843 -> .837 (L1 fails).
  - lr_ada_3e5: .627 -> .578; photo_exists .933; overall .845 -> .810 (L1, L2 fail).
  - lr_free_3e5: .602 -> .515; photo_exists .925; overall .841 -> .788 (L1, L2 fail).
  - lr_ada_1e4 (s42): .477 -> .485; photo_exists .778; overall .777 -> .676 (L1, L2 fail).
  - lr_ada_3e5_kl1 (s42): .477 -> .652 (L1 holds); photo_exists .867 (L2 fails).
  - The fixed rule for this case was "the trainer has another defect; stop and debug it, no benchmark evaluation".
    That is what happened overnight: reason_cost .1 penalised reasoning in all-correct groups, plus three released-
    trainer defects (per-sample clipped steps, bang-bang KL, token-mean loss). Phase B uses the repaired trainer, and
    its primary arm passes its own gate (above). No benchmark evaluation of the lr_test runs.
- Extra evaluation capacity (~11:45 EET): standard-g 24071432 (2 nodes, 12 h, common/workq_nodes.sbatch 4f02504d,
  budget 42,600 s) runs 16 more workers on the same full-protocol queue if it starts. Claims are atomic and workers
  exit when no unit is left, so a late start costs little. It was pending at priority 358 when submitted.
- ADA-sum units are added to the queue only after ADA-sum passes its own gate at step 1,500 (workers read the unit
  list when they start, so units appended later are picked up by later jobs, after the FREE-sum units).
- chain_pb5_v2 exits once every training run has reached step 1,500. Evaluation after that needs evaluation-only
  jobs (common/workq_nodes.sbatch on dev-g).

## 27 Nov ~14:50 EET: job 6 result, job 7, evaluation throughput, one side run stopped
- Job 6 (24070100) ended 14:39 EET. 3 more runs reached step 1,500 (pbk_adasum_s43, pbk_adasum_b0_s43, pbk_free_s42).
  Job 7 = dev-g 24076249 (2 training + 2 evaluation nodes) trains the other 9.
- Evaluation throughput: job 6's 16 workers finished 8 of 96 units and left 16 partial (they resume). That is about
  365 answers per GCD-h, so stage 1 needs ~230 GCD-h, about 5 jobs at 16 GCDs. The step-1,500 models reason longer than
  the step-500 ones, so units take 2-3 h each.
- Partial gate reads (descriptive):
  - pbk_adasum (s43 at 1,500; s42 1,158; s44 1,314): L1 +.110, L2 holds.
  - pbk_adasum_b0_s42 COLLAPSES on its live trajectory: overall .890 -> .579 and chart_arith .864 -> .456 at steps
    881-1,080. Together with s43's earlier drop, beta 0 is unstable; a nonzero KL is needed.
  - pbk_free (mean loss) s42 reached 1,500 and passes descriptively (L1 +.171), after its earlier collapse at step
    ~500-850 on the old code path; this arm has one seed and is not part of the evaluation plan.
  - pbk_adasum1e4: L1 +.084; pbk_freesum1e4: L1 +.016, overall .921 -> .883. lr 1e-4 does not help.
- DECISION (engineering, no gate or candidate affected): pbk_adasum_b0_s42 is removed from the chain spec
  (specs/phaseB3_q35.txt 8bff963b; the old spec is kept as phaseB3_q35.before_drop_b0s42.txt). It is a collapsing
  side arm, not a candidate. With it gone, at most 8 runs remain after job 7, so job 8 fits 1 training node + 3
  evaluation nodes (specs/next_eval.txt E=3). It speeds up the decisive measurement by ~50%.

## 27 Nov ~17:45 EET: job 8, idle-GCD workers, ADA-sum s42 degrading
- Job 7 (24076249) ended 17:34. Reached step 1,500: pbk_adasum_s44, pbk_adasum1e4_s42, pbk_freesum1e4_s42,
  pbk_adasum_b01_s42, pbk_ada_s42/s43. Left: pbk_adasum_s42 (1,286) and pbk_adasum1e4_s43 (1,368).
- Job 8 = dev-g 24081719: 1 training node + 3 evaluation nodes (24 workers). The 6 GCDs the 2 training runs leave
  idle on the training node now run 6 more workers as overlap steps (srun --jobid --overlap, ROCR_VISIBLE_DEVICES 2-7;
  checked: they load and generate). 30 workers in total. specs/next_eval.txt re-written (E=3) for job 9.
- Full-protocol queue: 22 of 96 units done at 17:41.
- Gate results at step 1,500 (formal for these arms, all secondary, none in the evaluation plan):
  - pbk_freesum1e4 (1 seed): FAIL (L1 +.034).
  - pbk_adasum_b01 (1 seed): PASS (L1 +.205; overall .875 -> .943).
  - pbk_ada, mean loss (2 seeds): PASS (L1 +.351; overall .836 -> .952).
- Instability (descriptive): pbk_adasum_s42 degrades after step ~1,090. Free accuracy by 50-step block falls from
  .93-.96 to .73-.82 and the reasoned share from .80 to .34. Some samples loop until the 1,024-token cap (for example,
  repeating "a string of 1000 'A' characters"), which slows it to ~130 steps per job. Its siblings s43/s44 are stable at
  step 1,500 (overall .950/.941). pbk_adasum1e4_s43 also collapses (overall .680, photo_exists .774 at steps
  1,169-1,368). The ADA-sum gate stays as fixed (mean of 3 seeds, W3 = 1,301-1,500) and is read when s42 reaches 1,500.

## 27 Nov ~21:00 EET: step-1,500 preview (descriptive) and the Phase C design (fixed before any Phase C run)
### Step-1,500 preview of FREE-sum (completed shards only; probe_score.py; not the verdict)
- Shards done at 20:30: s42 12/32 (9,567 requests), s43 19/32 (15,650), s44 16/32 (13,043). Scores:
  runs/full_20261127/preview_scores/.

  | seed | lower bound (unfinished = wrong) | finished only | unfinished |
  |---|---|---|---|
  | s42 | -6.40 [-7.57, -5.35] | -1.29 [-2.24, -0.24], p .02 | 523 |
  | s43 | -0.56 [-1.14, 0.06] | +0.81 [0.26, 1.38], p .005 | 170 |
  | s44 | -3.58 [-4.47, -2.71] | -2.48 [-3.31, -1.57], p < .001 | 128 |

- Why (diagnosis on the answers; scratchpad style_split.py, diagnosis only):
  - s44 now reasons on 98% of ChartQA items (mean 138 tokens; the base answers directly). On those items it scores 61.6
    vs the base's 85.6. Most lost answers are read cleanly ("262", "5"), so this is mostly real error, with a few
    sentence-form reads. A-OKVQA and RealWorldQA lose in the same way.
  - s42 degenerates. 523 answers are cut at 2,048 (AI2D 188, MMMU 118, MMBench 82), many of them loops (repeated
    backspace characters; "the user accidentally sent a blank message"). Mean tokens on AI2D: 577 (s43 243).
  - s43 keeps direct answers on short-answer benchmarks (ChartQA 6 tokens) and gains.
- Consequence for the fixed criterion (a significant gain in >= 2 of 3 seeds at step 1,500): it cannot be met.
  - s44 stays significantly negative even if every unfinished answer were right; ChartQA alone is -25.
  - s42's finished answers are significantly negative, and its unfinished ones are mostly loops.
  - The step-1,500 evaluation is still finished, for the record, at lower priority (standard-g 24071432 and spare
    eval nodes). The step-1,500 verdict is reported as fixed, and the endpoint is NOT moved for these seeds.
- Training-log reading: the bank's learnable part is saturated by steps 301-500 (chart_arith free accuracy .991 /
  1.000 / .965). The next 1,000 steps add no training signal but let the policy drift: reasoning spreads to
  short-answer benchmarks, answers lengthen, and some loop. The step-500 probes (finished-only +0.52 / +0.68 / +1.44)
  were better than step 1,500 on every seed.

### Phase C: FREE-sum with the endpoint at step 500, on fresh seeds (fixed now, before any Phase C run)
- Question: does the repaired FREE-sum recipe, stopped when its training signal is used up (step 500), give a
  significant paired gain over the base?
- Disclosure: step 500 is chosen after seeing exposed benchmark data on seeds 42-44 (the step-500 probe and the
  step-1,500 preview). For that reason the test uses NEW seeds 45, 46 and 47, and seeds 42-44 at step 500 are not used
  as evidence for the method. The benchmarks themselves are the same, so this is a confirmation with fresh training
  randomness and a one-bit endpoint choice (500 vs 1,500), not an independent test set.
- Recipe: identical to pbk_freesum (spec line unchanged except seed, name pbe_freesum, steps 500, save 500).
- Learnability gate (before any benchmark answer): mean over the 3 seeds, W1 = steps 1-100, W3 = steps 301-500.
  L1 chart_arith free accuracy +.10; L2 photo_exists W3 >= .95 and overall W3 >= W1 - .02.
- Verdict: full protocol at step 500 (32 shards, 2,048 cap, 16k re-run of unfinished answers, score_final, paired_test
  vs base_qwen35). Success: gain > 0 with p < .05 in >= 2 of 3 seeds. Also reported: mean +- SD over seeds and
  per-benchmark differences.
- Cost: training ~3 GCD x ~3 h (one dev-g job, alongside the two runs still training); evaluation ~150 GCD-h plus
  the 16k re-runs.
- Execution: chain_pb6 (as chain_pb5_v2, but a run counts as done at step_<its own steps>/SAVE_OK, not always 1,500).
  Phase C evaluation units go to a new queue runs/phaseC_20261127/queue, filled only after the gate is read.
- Launched (~20:38 EET): spec specs/phaseB3_q35.txt 3ed3cdcd adds pbe_freesum s45/46/47 (500 steps, save 500; old spec
  kept as phaseB3_q35.before_phaseC.txt). chain_pb6.sh (c6344a7f; tested locally on a fake run tree) replaced
  chain_pb5_v2 on the current job 24084754, so job 10 trains them with pbk_adasum_s42 and pbk_adasum1e4_s43.
  - My mistake while swapping: the stop command's own text contained the chain's name, so pgrep also matched (and
    killed) that remote shell before it started v6. Nothing else was affected: v5 had stopped, job 24084754 kept
    running, and v6 was started a minute later from a script file.
- Phase C evaluation queue (~23:30 EET): runs/phaseC_20261127/queue/units.tsv (a4ca6996), 96 units
  pbe_freesum_s{45,46,47}_step500__sh{0..31}. Each unit waits for all three step_00500/SAVE_OK, then runs
  gate_then.sh (e6c63032): the fixed gate.py with --end 500 (33f52a8c; Phase B output unchanged). The evaluation runs
  only if the gate prints PASS; otherwise the unit exits 3 without producing an answer. Tested: in the container on
  real logs (PASS runs; Phase C PARTIAL is blocked), and the exact chained form on the pbk_freesum checkpoints.
- Job 10 = dev-g 24088480 (23:16 EET): it trains pbe_freesum s45-47 (~2 steps/min, so step 500 falls early in job 11)
  plus pbk_adasum_s42 and pbk_adasum1e4_s43, and runs 27 workers on the step-1,500 queue (69/96 done at 23:22).
  specs/next_eval.txt points job 11's 3 evaluation nodes to the Phase C queue.

## 28 Nov ~02:15 EET: Phase C learnability gate FAILED (fixed rule); no Phase C evaluation
- pbe_freesum s45/46/47 reached step 500 at 01:03-01:11 EET (faster than the ~2 steps/min estimate). The gated
  units ran gate.py --end 500 pbe_freesum (gate.py be84c55e on LUMI) when all three SAVE_OK files existed:

  | seed | overall W1 -> W3 | chart_arith W1 -> W3 | photo_exists W1 -> W3 |
  |---|---|---|---|
  | s45 | .899 -> .894 | .905 -> .993 | .995 -> .958 |
  | s46 | .892 -> .910 | .972 -> .997 | .977 -> .989 |
  | s47 | .925 -> .914 | .926 -> .997 | .979 -> 1.000 |

  Mean: L1 chart_arith +.061 (needs +.10) FAIL; L2 photo_exists W3 .982, overall .905 -> .906 PASS. => FAIL.
- By the fixed rule, all 96 units exited 3 and were given up (queue/failed holds 192 marks). No Phase C benchmark
  answer was produced or read. Phase C stops here unless the user decides otherwise.
- Why L1 failed (training logs only; scratchpad w1diag.py). Free chart_arith accuracy by step window:

  | run | 1-25 | 26-50 | 51-100 | 101-200 | 301-500 |
  |---|---|---|---|---|---|
  | pbk_freesum s42 | .643 | .906 | .955 | .988 | .991 |
  | pbk_freesum s43 | .425 | .818 | 1.000 | .979 | 1.000 |
  | pbk_freesum s44 | .321 | 1.000 | .944 | .794 | .965 |
  | pbe_freesum s45 | .679 | .979 | 1.000 | 1.000 | .993 |
  | pbe_freesum s46 | .875 | 1.000 | 1.000 | .938 | .997 |
  | pbe_freesum s47 | .766 | .982 | 1.000 | .987 | .997 |

  - Every run learns chart_arith within its first 25-50 steps. W1 (steps 1-100) therefore already contains most of
    the learning, and the W1 -> W3 rise depends on how fast the first few dozen steps go and on few samples (steps
    1-25 hold only 4-8 chart_arith steps, 32-64 answers).
  - The Phase C seeds learned as fast or faster than seeds 42-44, so their W1 mean was higher (.934 vs .816) and the
    largest possible rise (1 - .934 = .066) was below the +.10 margin. For these seeds the gate could not pass even
    though the logs show learning (.68-.88 in steps 1-25 -> .99+).
  - My design mistake: I checked the gate's feasibility only against seeds 42-44 (W1 .78-.85). I did not check that
    the W1 window was wide enough to contain the fast learning, so a seed that learned faster could fail L1. Cost: the
    Phase C training (3 runs x 500 steps, ~3 GCD x ~2 h) gives no verdict, and job 11's 3 evaluation nodes were idle
    for ~8 minutes before I moved them to the 16k re-runs below.
  - I do not change the gate after seeing its outcome. A corrected learnability check (for example, accuracy of the
    step-0 and step-500 adapters on a fixed set of fresh training-distribution questions) would need a user decision,
    because it would be chosen after this failure.
- Job 11 = dev-g 24090915 (02:04 EET): trains pbk_adasum_s42 only (step 1,485 of 1,500). Its idle GCDs now run the
  step-1,500 FREE-sum 16k re-runs (the fixed verdict; below).

## 28 Nov ~02:13 EET: step-1,500 FREE-sum stage 2 (16k re-runs) started
- Stage 1: s43 and s44 complete (27,816 answers each); s42 has 31/32 shards (sh31's worker was cut by job 10's end;
  its stale claim is taken over in job 11).
- make_long_queue.py (c5bc297c) adds endpoints pbk_freesum_s{42,43,44}_step1500. Queue runs/full_20261127/long_queue_a:
  s43 313 cut-off answers (27 units), s44 283 (24 units); out runs/full_20261127/long. s42's queue (long_queue_b) is
  built by the worker that finishes its sh31, then joined by all workers.
- 31 workers on job 11 (24 on the 3 evaluation nodes, 7 on the training node's free GCDs 1-7), budget to the job's end.
  specs/next_eval.txt -> long_queue_a for any next job.
- My mistake (found 28 Nov 12:00 EET): job 11 ended at 02:42 EET, when its only training run (pbk_adasum_s42) reached
  step 1,500, because the batch script ends with the training step. The 31 overlap workers were killed after ~30 min
  (83 16k answers saved, resumable; no unit finished). With 0 runs left the chain exited, and nothing ran from 02:42 to
  12:00 EET (~9 h idle; my session had also stopped, so nobody noticed). I knew the run was 12 steps from its end and did
  not account for it.
- Restart (12:05 EET): long_queue_a units.tsv now starts with the stage-1 unit pbk_freesum_s42_step1500__sh31 (old
  file units.before_sh31.tsv); eval-only dev-g 24098047 (4 nodes x 3 h, workq_nodes.sbatch). s42's 16k queue is
  built after sh31 completes.

## 28 Nov ~16:50 EET: step-1,500 FREE-sum, s43 and s44 scored (frozen protocol); s42 16k re-run running
- long_queue_a finished (52/52 units; s42 sh31 + s43/s44 16k re-runs). Pulled to runs/full_20261127/final_answers/;
  scored with score_final.py into runs/full_20261127/final/ (results file scores_all.json there; base rebuilds 79.00);
  paired_test.py vs base_qwen35 (paired_vs_base.json, paired.log).

  | endpoint | avg11 | gain vs base [95% CI] | p |
  |---|---|---|---|
  | pbk_freesum_s43_step1500 | 79.78 | +0.78 [+0.30, +1.24] | .001 |
  | pbk_freesum_s44_step1500 | 76.82 | -2.19 [-2.83, -1.56] | < .001 |

- s44 per benchmark: gains on MathVista +3.8, MMMU +2.9, MMBench +2.7, MMStar +2.3, AI2D +1.3, POPE +0.8 (each p < .05);
  losses on ChartQA -23.6, A-OKVQA -11.2, RealWorldQA -5.4. The losses are the short-answer benchmarks where s44 now
  reasons (diagnosis 27 Nov). s43 keeps direct answers there and gains on MMBench +2.9, AI2D +1.4, A-OKVQA +1.2, POPE
  +0.7 (p < .05), with no significant loss.
- s42: 1,464 answers cut at 2,048 (AI2D 520, MMMU 331, MMStar 209, MMBench 207, MathVista 148, CV-Bench 48, ChartQA 1);
  queue long_queue_b, 122 units, dev-g 24101900 + LUMI chain worker_logs/chain_qb.sh (aa197498; resubmits until done,
  max 6 jobs). Estimated ~110-150 GCD-h.
- s42 paired preview (runs/full_20261127/preview_s42/preview.json; preview only, not the verdict): 344 of its cut-offs
  are questions base also cut. Gain vs base, cut-offs base finished = wrong / base credit / right: -4.88 / -1.43 /
  +0.50 (p .10 at the top). Strict bound with every cut-off right: +1.57 [+0.97, +2.18]. So s42 can reach a significant
  gain only if almost all of its cut-off answers (many are loops) finish right at 16k. It is still run, because s43 is
  significant and s42 therefore decides the fixed step-1,500 verdict (significant gain in >= 2 of 3 seeds).

## 30 Nov 2026 — repaired training path for future runs

The active trainer keeps the multimodal processor inputs and literal sampled token IDs through the policy and KL
forwards. The sampled stop token contributes to the loss. Padding after the stop token and any forced opener are
outside the policy loss. With `--fix_kl_ref`, equal-reward groups with positive KL weight still regularize against
the base. When adaptive KL is enabled for a grouped update, its coefficient stays fixed within the group.
Repaired checkpoints carry `multimodal-sampled-tokens-v1` and automatic resume selects the newest complete
checkpoint. Earlier runs retain their original source and readouts.

For a new final-answer fixed-bank protocol, `--learnability_probe SPEC.json` measures the base at step 0 and the
trained checkpoint at the declared endpoint. The specification contains `bank` (a bank JSON path relative to
the specification), `kind`, `min_gain` and `max_cut_increase`. Use fresh training-distribution images and the
same question, answer type and target schema as the training bank. The probe checks disjoint paths and RGB
pixels, uses identical greedy prompts and the same cutoff at both endpoints, and stops before training when
step-0 accuracy leaves insufficient headroom for the declared margin. `learnability_step_*.json` contains the
paired rows, input identities and gate result. Require `passed: true` before releasing the benchmark evaluation
under the new protocol. Phase B/C continue to use their archived gates.

For new presence/count banks, `make_queue.py --score RUN_DIR --score-final TOKEN_CAP` uses the training prompt
and the same cutoff and correctness code for hardness screening. Use a new run directory for the prospective
screen. The historical replay scoring remains available for the recorded experiments.
