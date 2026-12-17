# Ours: grounded curriculum

> Method-phase work from 21 Nov 2026 (hard, correctly answered questions; stage A/A2 and the fully unsupervised
> track) lives in [`hard_questions/`](hard_questions/README.md). The files below are the earlier curriculum work.

- **Train:** `train_dp.sbatch` -> `task_dp.sh` -> `worker_dp.sh` -> `python -m src.curriculum_train`.
  Each fit uses G GCDs (data parallel; probes, menus, samples and examples split
  across ranks, gradients summed). G=8 is one standard-g node per fit; with G=4,
  two fits share a node. A fit stops cleanly before its slot ends and resumes
  from `progress.json`, so 12-hour jobs can be chained with `--dependency=afterany`.
- **Checks:** `python -m src.curriculum_train --self-check` (84 arm combinations,
  serial) and `--dist-self-check 4` (serial vs 4-process: identical parameters,
  credits, probe scores; max difference 0.0).
- **Expected speed:** serial window 170-300 s. With G=8 the probe scoring and
  menu scoring split 8 ways and the four examples per update 4 ways; expected
  about 35-50 s per window, so 4,000 windows (8,000 updates) in about 2 days.
  To be measured in a short smoke run before any long run.
- **Evaluate:** in-domain scoped evaluation (`src/natural_eval.py`) on every
  checkpoint; eleven benchmarks on final checkpoints (`src/standard_benchmarks.py`).
