# Source code

One flat package (`src/`), imported as `src.<module>` or run as `python3 -m src.<module>`. Launchers live in
`experiments/methods/<method>/`; progress and decisions are in `../PROGRESS.md`. Files from finished earlier studies
(interventions, auditor runs, the September multi-backbone campaign, their tests) were moved to
`../archive/src_retired_20261009.tar.gz` on 9 Oct 2026; released runs keep their own pinned copy of `src/`.

## 1. The method: a Proposer that writes questions, a Solver that learns verified answers

| File | Role |
|---|---|
| `curriculum_train.py` | Trainer: config/bank validation, all arms, data-parallel windows, checkpoints and resume, CPU self-checks (`--self-check`, `--dist-self-check 4`). |
| `generative_window.py` | One training window: the Proposer writes 4 lines per image, the program verifies them, rewards (learnability x probe alignment), Solver and Proposer updates. |
| `question_grammar.py` | The question grammar, the verifier over component facts, and the open / multiple-choice / yes-no renderings (`python3 -m src.question_grammar` self-check). |
| `verified_train.py` | The model wrapper: loads Qwen3.5, builds the Solver and Proposer LoRA adapters, generation and token scoring. |
| `natural_train.py` | Pinned score/backward functions (supported-set likelihood). |
| `natural_evidence.py` | Evidence programs: spatial relations, counts, depth orderings, with certificates. |
| `multibackbone_model.py` | The same wrapper for Qwen2.5-VL-7B and Qwen3-VL-8B. |

## 2. Evidence and training data

| File | Role |
|---|---|
| `component_facts.py` | Runs the frozen components on an image pool: RT-DETRv2, Depth Anything V2, OWLv2, Florence-2 OCR, DePlot. |
| `perception_replacement.py` | The RT-DETRv2 detector exactly as used for the COCO bank. |
| `component_questions.py` | Compiles questions from component facts and audits each family's error. |
| `component_error.py` | Detector error against COCO val2017 annotations (audit only). |
| `curriculum_bank.py` | Builds training banks: `mixed` (menus, probes, held-out) and `generative` (images + facts only). |
| `natural_data.py` | Category vocabulary and shared data helpers. |

## 3. Evaluation

| File | Role |
|---|---|
| `standard_benchmarks.py` | Benchmark prompts and input encoding used by `experiments/methods/common/eval_peft.py`. |
| `standard_benchmark_score.py` | Official MMMU / A-OKVQA / TextVQA scoring. |
| `extended_benchmarks.py` | Answer extraction for the other benchmarks (used by the quick-bench scorers). |
| `export_peft.py` | Exports a trained Solver as a standard PEFT adapter. |
| `indomain_eval.py`, `indomain_score.py` | In-domain held-out evaluation, scored against COCO. |
| `self_parse_eval.py`, `self_parse_score.py` | The model's own parse vs external evidence (comparison with VQS). |

## 4. Infrastructure

`lumi.py` runs commands on LUMI through the office machine.

## 5. Kept only because a module above imports a helper from it

`auditor_protocol`, `auditor_score`, `decoder_checkpoint`, `multibackbone_score`, `natural_eval`, `natural_score`,
`natural_sparse`, `perception_compare`, `perception_compare_score`, `perception_evidence`, `proposer_diagnostic`,
`scoped_instances`, `scoped_reference`, `scoped_score`, `semantic_audit`, `serialization_score`, `spatial_transfer`,
`verified_tasks`, `visual_board`, `visual_board_probe`. These belong to finished studies; the helpers they provide
(for example the Solver prompt in `auditor_protocol`) can be moved into the files above and these archived, after a
full re-test.
