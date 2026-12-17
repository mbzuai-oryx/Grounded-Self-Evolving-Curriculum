# Bias diagnosis: claims, measurements and decision rules (pre-registered 10 Nov 2026)

Written before any Phase B or C result exists. Rules below are not changed after results; any later change is an
amendment, dated, with the reason, and the original rule is still reported.

## Facts fixed before this plan (from code and existing logs only)

- EvoLMM's solver update is REINFORCE with a running-mean baseline (momentum 0.9), not group-normalised (GRPO).
  Reward per sample = p(answer among the 5 samples)^0.7 x length penalty. So a unanimous question gives every
  sample the maximum reward and a POSITIVE advantage whenever the running baseline is below it: EvoLMM actively
  reinforces unanimous answers, right or wrong. A zero-gradient "dead zone" at unanimity holds for group-normalised
  methods (GRPO), not for EvoLMM. The two mechanisms are kept separate below.
- Four EvoLMM training logs exist (runs/methods/evolmm/*/iter_log.jsonl on LUMI): each step stores image, question,
  5 answers, rewards, entropy. Unanimous share rises during training in all four; mean proposer reward falls in the
  Qwen3.5 and Qwen3-VL runs (PROGRESS.md, 10 Nov). Early checkpoints of these runs were deleted by EvoLMM's
  auto-resume; only steps 3000-6000 (Qwen3-VL), 4000-6000 (Qwen2.5-VL), 4000-5000 (Qwen3.5) remain.

## Claims under test

**S1 (solver, amplification).** Under agreement reward the solver becomes more self-consistent without becoming
correspondingly more correct, so confident wrong answers increase.
**S2 (solver, cost).** Replacing the agreement label with the human label, everything else equal, improves the
solver on held-out data and on the eleven benchmarks.
**P1 (proposer, payment).** In natural EvoLMM training, the entropy reward pays invalid questions (ambiguous,
unanswerable from the image, or with no single short answer) more often than valid ones.
**P2 (proposer, learning).** Learning the proposer with this reward does not improve the solver over a frozen
proposer (the proposer adds no useful curriculum), or makes it worse.

## Measurements

| ID | What | Data | Cost |
|---|---|---|---|
| A1 | Recompute every legacy bias number from its primary record | legacy archive (read only) | CPU |
| A2 | Log trends per 500 steps with block-bootstrap 95% CIs | 4 EvoLMM iter logs | CPU |
| A3 | Which competitor methods use agreement / entropy rewards and which advantage estimator | code/ | reading |
| B5 | Label 600 logged training questions (stratified: run x training third x agreement 5/5, 4/5, 3/5, <=2/5): valid?, majority answer correct? Judge = Qwen3-VL-32B-Instruct; audit of 150 by a human (fallback: Claude) | iter logs + images | ~4 GPU-h |
| B6 | Replay: base and every kept checkpoint answer fixed sets with EvoLMM's exact solver prompt and sampling (T=1, top-p 1, 5 samples, 128 tokens): (a) 1,000 logged questions from steps 1-1000, (b) 1,000 held-out VQAv2-train questions with human answers, (c) 1,100 benchmark items (100 per benchmark; evaluation only, never training) | checkpoints | ~40 GPU-h |
| C7 | EvoLMM Qwen3.5, paper settings, 6,000 steps: frozen proposer (seeds 42, 43) vs learned (seed 43; seed 42 = existing run). Checkpoints every 500, all kept | COCO unlabeled (as before) | 3 x ~35 GCD-h |
| C8 | EvoLMM solver on a fixed VQAv2-train bank (6,000 questions, one per image, natural type mix, no filtering by answers), proposer off: agreement label (published reward) vs human label (VQA accuracy, same shaping). Seeds 42, 43. Checkpoints every 500 | VQAv2 train (not an evaluation benchmark; COCO train2014 photos, near-duplicate check against all benchmark images) | 4 x ~35 GCD-h |

All endpoints are scored with the shared evaluator (27,816 answers). Report mean +- SD over seeds; proportions with
95% bootstrap CIs over items.

## Decision rules

Judge validity (B5): the judge is used only if it agrees with the audit on >= 80% of items for "majority answer
correct" and >= 75% for "question valid". Otherwise only the audited items are reported and B5 conclusions use them.

- **S1 supported** if on B6(b) (human answers) the share of unanimous-wrong items at the last checkpoint of the
  Qwen3.5 and Qwen3-VL runs exceeds base by >= 2.0 points in both, and in C8 the agreement arm's unanimous-wrong
  share on held-out rises by >= 2.0 points over base in both seeds while the human-label arm's rises by <= 0.5.
  **S1 rejected** if unanimous-wrong does not rise by >= 0.5 in any of these. Otherwise "mixed".
- **S2 supported** if human-label minus agreement-label is >= +0.5 avg11 (mean of 2 seeds, same sign in both seeds)
  or >= +2.0 points held-out VQAv2 accuracy (same sign in both seeds). **S2 rejected** if both differences are
  within +-0.3 / +-1.0. Otherwise "unresolved".
- **P1 supported** if, in B5, the invalid share among questions in the reward band (entropy 0.5-1.3 nats) is
  >= 10 points higher than among unanimous questions (entropy 0), and the 95% CIs do not overlap. **P1 rejected** if
  the difference is <= 3 points. Otherwise "unresolved".
- **P2:** learned minus frozen avg11 (mean of 2 seeds). "Proposer learning helps" if >= +0.3 with the same sign in
  both seeds; "harms" if <= -0.3 with the same sign; "no effect" if within +-0.3; otherwise "unresolved".
  Secondary: judged invalid share of learned vs frozen questions (300 each, steps 4000-6000).

Ownership of conclusions: a rejected claim is reported as rejected, in the paper and in PROGRESS.md.

## Amendments (each dated, made before the result it affects exists)

- 10 Nov 2026, before any C7 run started: the existing learned seed-42 run (evolmm6k_q35_s42) has kept checkpoints only
  at steps 4000 and 5000 (its later steps were not kept). C7's primary endpoint is therefore step 5,000 for all arms
  (new runs keep every 500-step checkpoint); step 6,000 is reported for seed 43 as secondary.
- 10 Nov 2026: B6(c) (benchmark items with sampling) is deferred until B6(a,b) and C8 are done; it is not used by any
  decision rule above.
- 10 Nov 2026: the B5 audit (150 items, `runs/bias_diagnosis/b5_audit_claude.jsonl`) was labelled by Claude, blind to
  all judge outputs (the 10 judge-test items were excluded from the audit sample). A human audit by the user, if done,
  will be reported alongside it.
- 10 Nov 2026, before any full B6 result exists (only the 20-item GPU tests were looked at for format): on human-answer
  sets, an item is "unanimous-wrong" when all 5 normalised answers are identical and that answer's VQA accuracy is 0
  (no annotator gave it). "Last checkpoint" = step 5000 (Qwen3.5), 6000 (Qwen3-VL). Differences vs base are paired by
  item with a 4,000-resample item bootstrap.
- 10 Nov 2026, before any C7/C8 run trained: the first smoke (23610313) found that the released EvoLMM code gives the
  proposer ZERO gradient on a fresh start (PolicyUpdater.step leaves use_adapter() before backward; PEFT's set_adapter
  then disables requires_grad on the inactive proposer adapter). CPU probe in both environments: proposer gradient 0;
  solver unaffected. Kept proposer checkpoints agree: Qwen3-VL 6k run proposer lora_B all zero at steps 3000, 4000 and 6000
  [corrected 10 Nov, before any C result: it resumed once (step 4476 -> 3000) and stayed exactly zero]; Qwen3.5 and Qwen2.5-VL proposers non-zero only after resumes, where EvoLMM nests a PeftModel
  inside a PeftModel. Second released defect: use_adapter(None) calls PEFT's disable_adapter() without `with`, a
  no-op, so the KL "reference" is the active adapter (solver: itself, KL ~0). Consequences for this protocol:
  (1) C7 learned arm uses --fix_proposer_grad (re-activates the policy's adapter for backward/step; CPU probe: solver
  weights bit-identical to released code, proposer gradient non-zero); the KL defect is left as released in every arm.
  (2) every C run uses --fresh_only (no nested resume; one 70 h job each). (3) the existing evolmm6k_q35_s42 run is
  NOT a learned-proposer run (frozen until its first resume), so it is excluded from C7; a new learned seed 42 is run.
  The earlier step-5000 amendment is withdrawn: C7's primary endpoint is step 6,000 for all four C7 runs.

Amendment, 10 Nov 2026 (written after the B6 replay files existed but BEFORE any B6 statistic was computed or viewed;
it adds a secondary analysis and changes nothing in the primary rule): format check of the replay outputs showed that
base models often answer without the <answer> tag (q35 base 27-36% of samples, q3vl 18-28%, q25 45-60%), while trained
checkpoints almost always give a short answer (q3vl checkpoints never use the tag but answer in 1-3 words). For q35
base many untagged samples are long sentences or truncated reasoning, which after normalisation can never be unanimous
or match a human answer. Unanimity and unanimous-wrong can therefore rise from format learning alone. Secondary
(sensitivity) analysis, reported next to the primary one: the same paired base-vs-checkpoint comparison restricted
to items where all 5 normalised answers have <= 5 words at BOTH endpoints; plus the per-endpoint share of samples with
> 5 words. The S1 primary verdict still uses the pre-registered measure; if primary and sensitivity disagree in
direction or in crossing the 2.0-point threshold, S1 part 1 is reported as "confounded by answer format".

Amendment, 12 Nov 2026 (before any C7/C8 result exists): all 8 C runs (jobs 23613687-94) died on 11 Nov at steps
3,000-5,000 with "Disk quota exceeded" (the project's shared scratch FILE-count quota, 1.9M of 2.0M). They are not
used for any C7/C8 endpoint and are kept on scratch only as a record. The 8 runs are restarted from step 0 with the
identical command, seeds, train.py and flags; the only change is the output location (`runs/bias_controls_r2`
via `OUT_ROOT` on fast storage) after a 10-step GPU test of that exact command. All
decision rules and endpoints (step 6,000) are unchanged.
