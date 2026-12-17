# A3: how each self-evolving method labels the solver and rewards the proposer (from the code, 10 Nov 2026)

| Method | Proposer and its reward | Solver label / reward | Policy update | Where in code |
|---|---|---|---|---|
| EvoLMM | learned; Gaussian band-pass on the entropy of 5 solver answers (mu .90, sigma .35) | agreement: each sample gets p(its answer among the 5)^0.7 x length factor; no external label | REINFORCE, EMA baseline (momentum .9), adaptive KL | `evolmm/code/src/train.py` 1026-1060 (rewards), 601 (advantage), 849 (baseline) |
| VisPlay | learned; min(c, 1-c) where c = solver self-consistency (majority share), minus penalties | silver label = solver majority answer; only questions with c in [0.3, 0.7] are kept for solver training | GRPO (verl) | `visplay/code/train_examples/reward_function/cot_val.py:206`; `question_evaluate/evaluate.py:197`; `question_evaluate/upload.py:47`; `cot_config.yaml` adv_estimator grpo |
| MM-Zero | learned (proposer + coder); difficulty min(c, 1-c) from solver self-consistency, plus diversity/solvability terms | silver label = solver majority answer ("hard_answer passed but NOT used"); filter c in [0.3, 0.8] (legacy flags) | GRPO (verl) | `mmzero/.../reward_function/proposer_reward.py:819-869`; `question_evaluate/evaluate_imagefree.py:310-353`; `upload_imagefree.py` |
| VISE | none (no question generation) | self-consistency under augmentation: geometric box invariance + the model's own visibility judgement | REINFORCE, EMA baseline | `vise/code/vise/trainer.py:63-150, 290-323` |
| CVPD | none learned (fixed discovery score over crops: JSD and entropy gates) | self-distillation from the model's own crop view (contrastive, token level) | distillation loss | `cvpd/code/cvpd/discovery.py:286-343`, `objective.py` |

## What this means for the bias claims

- Solver labels come from the solver itself in all five methods. Three (EvoLMM, VisPlay, MM-Zero) use the solver's own
  majority or agreement; VISE and CVPD use the solver's own consistency across views.
- The exact failure differs with the update rule:
  - GRPO with majority labels (VisPlay, MM-Zero): a unanimous group has zero advantage (dead zone), but both filter
    such questions out anyway (keep c <= 0.7 / 0.8). The live risk is training toward a WRONG majority at
    c = 0.4-0.8.
  - EvoLMM (EMA baseline): no dead zone; unanimous answers get the largest positive advantage (100% of unanimous
    steps in all four logged runs, `results/bias_log_trends_20261110.json`), so unanimous wrong answers are
    actively reinforced.
- Proposer rewards in the three proposer methods all target solver uncertainty (entropy band, or min(c, 1-c)).
  None checks that the question is valid or that the label is right.

So the measurements that matter for every method are (1) how often the solver's majority is wrong on its own training
questions, by agreement level (B5), and (2) how often uncertainty-targeted questions are invalid (B5, P1).
