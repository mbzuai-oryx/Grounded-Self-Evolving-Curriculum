# One folder per method

Each folder holds the launch scripts, configs and notes for training and
evaluating one method on LUMI. Method code itself is not copied here: ours is
`src/` (shared), each other method's upstream repository is in its folder's `code/`.
Every method is evaluated with the same harness (`src/standard_benchmarks.py`,
eleven benchmarks, our prompts and parsers) and trained on the same COCO
unlabeled2017 photographs.

| Folder | Method | Code | Backbone(s) | Status |
|---|---|---|---|---|
| `ours/` | grounded curriculum | `src/curriculum_train.py` | Qwen3.5-9B, Qwen2.5-VL-7B, Qwen3-VL-8B (+ families) | multi-GPU path CPU-checked; not run |
| `evolmm/` | EvoLMM | `evolmm/code/src/train.py` | Qwen2.5-VL-7B | code fetched; not run |
| `vise/` | VISE | `vise/code/train.py` | Qwen3-VL-8B | code fetched; not run |
| `cvpd/` | CVPD | `cvpd/code/train.py` | Qwen3-VL-8B | code fetched; not run |
| `visplay/` | VisPlay | `visplay/code` (verl + vLLM) | Qwen2.5-VL-7B | code fetched; ROCm port unknown |
| `mmzero/` | MM-Zero | `mmzero/code` (verl + vLLM) | Qwen3-VL-8B | code fetched; ROCm port unknown |

Rule: nothing in these folders is launched without the user's explicit yes.
