<div align="center">

<h1>What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models [ICLR 2027 🔥]</h1>

[Ritesh Thawkar](https://scholar.google.com/citations?user=9-2AnjQAAAAJ&hl=en) <sup>1*†</sup> &nbsp;
[Sara Ghaboura](https://scholar.google.com/citations?hl=en&user=SjjZ_v4uuUAC) <sup>1*</sup> &nbsp;
[Omkar Thawakar](https://omkarthawakar.github.io) <sup>1</sup> &nbsp;
[Salman Khan](https://scholar.google.com/citations?hl=en&user=M59O9lkAAAAJ) <sup>1</sup>
<br>
[Fahad Shahbaz Khan](https://scholar.google.com/citations?user=zvaeYnUAAAAJ&hl=en&oi=ao) <sup>1,2</sup> &nbsp;
[Jorma Laaksonen](https://scholar.google.com/citations?user=qQP6WXIAAAAJ&hl=en) <sup>3</sup> &nbsp;
[Rao M. Anwer](https://scholar.google.com/citations?hl=en&user=_KlvMVoAAAAJ) <sup>1</sup>

<sup>1</sup>Mohamed bin Zayed University of AI &nbsp;&nbsp;
<sup>2</sup>Linköping University &nbsp;&nbsp;
<sup>3</sup>Aalto University

[![arXiv](https://img.shields.io/badge/arXiv-2612.29446-8FB8E8?style=flat&labelColor=5B7DB1)](https://arxiv.org/abs/2612.29446)
[![Our Page](https://img.shields.io/badge/Visit-Our%20Page-A9CCF0?style=flat&labelColor=5B7DB1)](https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/)
[![HuggingFace Models](https://img.shields.io/badge/HuggingFace-Models-FFD21E?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=5B7DB1)](https://huggingface.co/Ritesh-hf/Grounded-Self-Evolving-Curriculum)
[![Video](https://img.shields.io/badge/Watch-Explainer%20Video-B4C3F0?style=flat&labelColor=5B7DB1)](https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/#video)
[![GitHub issues](https://img.shields.io/github/issues/mbzuai-oryx/Grounded-Self-Evolving-Curriculum?color=BBDDF2&labelColor=5B7DB1&label=issues&style=flat)](https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum/issues)
[![GitHub stars](https://img.shields.io/github/stars/mbzuai-oryx/Grounded-Self-Evolving-Curriculum?color=CFE5F8&labelColor=5B7DB1&style=flat)](https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum/stargazers)

<em><sup>*Equal contribution &nbsp;&nbsp; †Corresponding author</sup></em>

<img src="docs/static/images/line.png" height="9px">

<b>If you like our project, please give us a star ⭐ on GitHub for the latest update.</b>

<img src="docs/static/images/line.png" height="9px">

</div>

## <img src="https://github.com/user-attachments/assets/1abcf195-ad44-4500-a14b-f1a4bef9b748" width="40" height="40" alt="updates"> Latest Updates

🔥🔥 **[17 Dec 2026]** Our paper is accepted to ICLR 2027.<br>
🔗🌐 **[18 Dec 2026]** The [project page](https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/) and explainer video are live.<br>
🔗📄 **[18 Dec 2026]** [arXiv paper](https://arxiv.org/abs/2612.29446), training and evaluation code, and [HuggingFace model checkpoints](https://huggingface.co/Ritesh-hf/Grounded-Self-Evolving-Curriculum) are released.

---

## 💡 Overview

Self-evolving multimodal models improve without human labels: a **Proposer** asks questions about unlabeled images and a **Solver** learns to answer them. Current methods derive both training signals from the Solver. The majority answer becomes the label, and disagreement becomes the reward for asking questions. Both signals can fail.

Our **grounded learning curriculum** separates the two decisions:

| Decision | Earlier self-evolving loops | Ours |
|---|---|---|
| **What to trust** (Solver target) | The Solver's own majority vote | Answer sets supported by a frozen object detector |
| **What to learn** (Proposer credit) | Answer entropy or disagreement | Measured Solver progress on separate probe images |

It uses no task-specific question–answer labels, teacher model, or answer judge. **Only the Solver runs at inference, without the detector.**

<p align="center">
  <img src="docs/static/images/teaser.png" width="95%" alt="Proposer bias, Solver bias, and our grounded learning curriculum">
</p>
<p align="center"><em><b>Figure 1.</b> <b>Left:</b> Proposer bias favors invalid or unhelpful questions. <b>Center:</b> Solver bias reinforces a shared wrong answer. <b>Right:</b> our curriculum grounds questions in detected objects and trains on supported answer sets.</em></p>

---

## 🌟 Highlights

- **+3.03 points on average over 11 benchmarks** with Qwen3.5-9B (75.58 → 78.61), led by CV-Bench (+4.85) and MMBench (+4.80).
- **Consistent across six models.** Average gains are +2.88 on Qwen2.5-VL-7B and +2.60 on Qwen3-VL-8B. InternVL3.5-8B, LLaVA-OneVision-7B, and Gemma3-12B-IT improve on every benchmark tested.
- **Evidence beats agreement.** Detector-supported targets outperform majority-vote targets by **2.43 points** on the benchmark average.
- **Learning what to teach helps further.** A progress-credited Proposer adds **1.30 points** over a frozen one (95% CI [0.80, 1.80]).
- **Small teaching set.** Training uses 851 compiled questions from 256 unlabeled photographs.

---

## <img src="https://github.com/user-attachments/assets/57f307d0-ea7a-424f-900d-c1840702df32" width="40" height="40" alt="diagnosis"> Why Self-Evolving Signals Fail

- **Solver bias: agreement is not correctness.** When the majority answer is wrong, all five sampled answers agree on it in **14.5–76.7%** of cases, across seven checkpoints on POPE and HallusionBench. No score computed only from vote counts can flag these errors.
- **Proposer bias: disagreement is not teaching value.** On synthetic scenes with checkable answers, training the Proposer on an entropy reward raises invalid questions from **20.8% to 36.5%**.

<p align="center">
  <img src="docs/static/images/bias_evidence.png" width="85%" alt="Unanimous error rates for seven checkpoints and invalid question rates under four rewards">
</p>
<p align="center"><em><b>Figure 2.</b> <b>(a)</b> Share of wrong majority answers on which all five samples agree. <b>(b)</b> Share (%) of questions written by a Qwen3.5-4B Proposer after 64 updates with each reward.</em></p>

---

## <img src="https://github.com/user-attachments/assets/a560eb5d-9850-41fb-8eae-76cad05f9a61" width="35" height="35" alt="pipeline"> Grounded Learning Curriculum

<p align="center">
  <img src="docs/static/images/framework.png" width="95%" alt="Four stages of the grounded learning curriculum">
</p>
<p align="center"><em><b>Figure 3.</b> Overview of the grounded learning curriculum.</em></p>

1. **Grounded candidates.** A frozen RT-DETRv2 detector finds objects in an unlabeled image. A fixed compiler turns them into spatial questions $q$, each with its set of supported answers $W(I,q)$.
2. **Learned selection.** The Proposer scores each candidate from the image and question alone, then samples two batches, $B_0$ and $B_1$.
3. **Matched Solver trials.** Two identical Solver copies each take two updates on one batch. Their progress, $U_0$ and $U_1$, is measured on 64 held-out probe questions from separate images.
4. **Commit and credit.** The Proposer is credited with $\Delta = U_0 - U_1$, while an independent fair coin picks the Solver branch that continues.

The Solver maximizes the total probability of all supported answers:

```math
\mathcal{L}_{\text{Solver}} = -\log \sum_{a \in W(I,q)} p_\theta(a \mid I, q)
```

---

## <img src="https://github.com/user-attachments/assets/c3285d8f-7659-4d7b-8f7e-ffda9b7b2758" width="40" height="40" alt="results"> Quantitative Evaluation and Results

### Comparison with Self-Evolving Methods

| Model | Method | MMMU | A-OKVQA | MMStar | MMBench | RWQA | AI2D | ChartQA | MathVista | POPE | HallB | CV-Bench |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-VL-7B** | Base | 51.78 | 66.57 | 62.33 | 83.08 | 70.07 | 82.90 | 86.40 | 69.00 | 88.16 | 69.51 | 80.17 |
| | EvoLMM† | 52.01 | – | – | – | 69.9 | 83.41 | 86.70 | 70.52 | 88.4 | – | – |
| | VisPlay† | 38.27 | – | – | – | 69.67 | – | – | – | – | **92.32** | – |
| | **Ours** | **54.85** | **68.95** | **65.38** | **87.54** | **73.16** | **85.40** | **86.84** | **72.27** | **89.57** | 72.84 | **84.87** |
| **Qwen3-VL-8B** | Base | 60.56 | 65.64 | 65.33 | 85.14 | 70.59 | 83.74 | 84.92 | 60.60 | 88.63 | 71.82 | 86.72 |
| | MM-Zero‡ | 61.22 | 65.61 | 64.93 | 84.97 | 69.67 | 83.74 | 84.24 | 62.30 | 88.32 | 70.98 | 86.63 |
| | CVPD† | – | – | – | 86.10 | 71.07 | 84.63 | – | – | – | – | 88.27 |
| | VISE† | 52.69 | – | – | 85.46 | 70.03 | 84.10 | **85.41** | – | **90.32** | – | – |
| | **Ours** | **63.81** | **67.49** | **68.33** | **89.29** | **72.98** | **86.32** | 85.24 | **62.93** | 90.21 | **74.52** | **91.22** |
| **Qwen3.5-9B** | Base | 64.11 | 64.50 | 70.87 | 83.51 | 75.56 | 85.36 | 86.12 | 53.80 | 89.28 | 72.13 | 86.16 |
| | **Ours** | **67.52** | **66.69** | **74.07** | **88.31** | **78.47** | **88.01** | **86.52** | **57.93** | **90.88** | **75.29** | **91.01** |

<sub>Accuracy (%). Ours: mean over three seeds after 8,000 Solver updates, with deterministic parsers and no model judge; Qwen3.5-9B runs with thinking disabled. † Published scores under each paper's own protocol, not directly comparable. ‡ Released round-5 checkpoint evaluated once with our pipeline. RWQA: RealWorldQA. HallB: HallusionBench.</sub>

### Generalization to Other Model Families

| Model | MMMU | MMStar | MMBench | RWQA | AI2D | MathVista | HallB | Avg. |
|---|---|---|---|---|---|---|---|---|
| InternVL3.5-8B | 57.44 | 66.53 | 82.39 | 63.92 | 82.25 | 71.10 | 68.45 | 70.30 |
| **+ Ours** | **61.60** | **69.55** | **85.59** | **66.62** | **84.41** | **74.85** | **70.25** | **73.27** |
| LLaVA-OneVision-7B | 47.22 | 57.33 | 80.93 | 64.05 | 78.04 | 53.90 | 60.15 | 63.09 |
| **+ Ours** | **51.21** | **61.01** | **86.28** | **67.37** | **81.72** | **58.41** | **62.41** | **66.92** |
| Gemma3-12B-IT | 51.33 | 53.20 | 76.20 | 51.50 | 77.98 | 42.50 | 59.41 | 58.87 |
| **+ Ours** | **55.69** | **56.50** | **79.88** | **55.22** | **81.77** | **47.61** | **61.76** | **62.63** |

<sub>Accuracy (%), single seed, 8,000 Solver updates.</sub>

---

## <img src="https://github.com/user-attachments/assets/508bcdab-08e2-48e0-b89f-94b76190fdc0" width="40" height="40" alt="ablations"> What Drives the Gains?

| Solver target | Proposer credit | In-domain | 11-bench Avg. | CV-Bench | MMBench | MathVista | POPE |
|---|---|---|---|---|---|---|---|
| Base model | – | 69.82 | 75.58 | 86.16 | 83.51 | 53.80 | 89.28 |
| Agreement | Entropy (EvoLMM) | 72.00 | 75.99 | 87.47 | 85.09 | 56.07 | 88.66 |
| Agreement | Progress | 72.41 | 76.18 | 87.78 | 85.34 | 55.90 | 88.87 |
| Evidence | Frozen | 82.29 | 77.31 | 88.81 | 86.31 | 56.83 | 89.86 |
| Evidence | Uniform | 82.16 | 77.19 | 88.64 | 86.18 | 56.73 | 89.79 |
| Evidence | Entropy | 80.90 | 77.21 | 88.58 | 86.36 | 56.67 | 89.74 |
| **Evidence** | **Progress (Ours)** | **84.63** | **78.61** | **91.01** | **88.31** | **57.93** | **90.88** |

<sub>Accuracy (%), Qwen3.5-9B, mean over three seeds. In-domain: 1,839 held-out spatial questions scored against COCO annotations.</sub>

<p align="center">
  <img src="docs/static/images/ablation_curves.png" width="90%" alt="In-domain accuracy and question selection over 8,000 Solver updates">
</p>
<p align="center"><em><b>Figure 4.</b> Evidence targets keep improving the Solver while agreement targets stall near 72%. Progress credit pulls ahead of frozen and entropy-credited Proposers, and keeps selecting questions the Solver has not yet solved.</em></p>

### Key Findings

- **Evidence corrects confident errors.** On the 44 questions where the base model is unanimously wrong and the detector supports another answer, agreement training keeps the wrong label every time. Evidence training corrects **36%** of those answers.
- **Larger menus help the Proposer.** Its in-domain advantage over a frozen Proposer grows from +2.21 to +3.44 points as candidates per image rise from 3 to 7.
- **Extra compute does not explain the gain.** At equal wall-clock time, our method stays 1.24 points ahead of single-branch fine-tuning on the benchmark average.
- **The evidence source sets the limits.** 10.9% of detector-supported answers are false under COCO annotations, and ChartQA, which the question grammar never covers, barely changes (+0.40).

<p align="center">
  <img src="docs/static/images/two_teachers.png" width="80%" alt="Agreement and evidence training on questions the base model gets unanimously wrong">
</p>
<p align="center"><em><b>Figure 5.</b> Same question, two teachers: agreement and evidence training on the 69 questions where all five base-model answers share a wrong label.</em></p>

---

## <img src="https://github.com/user-attachments/assets/e8e2980a-ab6d-4b71-8906-c385e0c4d19e" width="40" height="40" alt="qualitative"> Qualitative Results

<p align="center">
  <img src="docs/static/images/qualitative.png" width="95%" alt="Four spatial questions answered correctly after grounded training">
</p>
<p align="center"><em><b>Figure 6.</b> Base model → trained Solver. The curriculum teaches 2D relations (a, b); distance (c) and depth (d) show transfer beyond them. More examples, including failures, are on the <a href="https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/#qualitative">project page</a>.</em></p>

---

### <img src="https://github.com/user-attachments/assets/f96214d4-5aa2-4424-aca2-82519a1951bf" width="28" height="28" alt="structure"> Project Structure

```text
.
├── docs/                       # Project page and qualitative examples
├── glc/                        # Installable Python package & unified CLI (`pip install -e .`)
│   ├── inference.py            # Standalone HuggingFace + PEFT inference (`GroundedVLM`, 16k continuation)
│   ├── consolidation.py        # Exact rank-(r1 + r2) block-diagonal LoRA direct-sum consolidation
│   ├── curriculum.py           # Grounded high-resolution task specs & generators
│   ├── probe.py                # Pixel-disjoint HeldoutProbe learnability gate interface
│   ├── pipelines.py            # Canonical training, evaluation, scoring, and paired-bootstrap runners
│   └── cli.py                  # Unified CLI (`glc list-adapters | predict | consolidate | train-joint | ...`)
├── experiments/
│   ├── bias_diagnosis/         # Solver unanimous-error prevalence & Proposer bias diagnostics
│   └── methods/
│       ├── common/             # Unified 11-benchmark evaluator (`eval_peft.py`), `score_final.py`, `paired_test.py`
│       ├── evolmm/code/src/    # Shared multimodal RL core (`VLMCore`, `PolicyUpdater`, Dr. GRPO + EOS replay)
│       └── ours/               # Grounded Bank, Online Joint Proposer-Solver RL (`v3_joint_train.py`), `HeldoutProbe`
├── release/                    # Gate-verified Solver PEFT configs, gate receipts, and SHA-256 `MANIFEST.json`
├── results/                    # Measured 11-benchmark scores and 10,000-resample paired bootstrap tests
├── src/                        # Multimodal prompt encoding, detector/chart verifiers, and benchmark parsers
└── tests/                      # Unit tests for `glc` package, LoRA consolidation, and answer extraction
```

### <img src="https://github.com/user-attachments/assets/2e19e70d-4f4d-4a98-a200-854a80de3cb9" width="28" height="28" alt="download"> Installation & Quickstart Inference

**Requirements:** Python $\ge 3.10$ and PyTorch $\ge 2.5$ (CUDA or ROCm).

```bash
git clone https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum.git
cd Grounded-Self-Evolving-Curriculum
pip install -r requirements.txt
pip install -e .

# Run fast verification tests and inspect gate-verified adapters
python3 -m unittest discover -s tests -p "test_*.py" -v
glc list-adapters
```

**Standalone Python Inference** (only the Solver LoRA adapter runs at test time — zero external detectors or OCR). Pretrained gate-verified adapters are hosted on [HuggingFace Hub (`Ritesh-hf/Grounded-Self-Evolving-Curriculum`)](https://huggingface.co/Ritesh-hf/Grounded-Self-Evolving-Curriculum):

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B"
processor = AutoProcessor.from_pretrained(base_id)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base_model,
    "Ritesh-hf/Grounded-Self-Evolving-Curriculum",
    subfolder="adapters/qwen35_9b_glc_v4_s43",
)
model.eval()
```

Or using the local `glc` CLI / Python wrapper:

```python
from glc import GroundedVLM

vlm = GroundedVLM(
    base_model="Qwen/Qwen3.5-9B",
    adapter_path="release/adapters/qwen35_9b_glc_v4_s43",
    device="cuda:0",
    dtype="bfloat16",
)
pred = vlm.predict(
    image="docs/static/images/qual/chartqa_1165.jpg",
    question="What is the difference between the two highest bars?",
)
print("Final answer:", pred.final_answer)
```

Or from the command line:

```bash
glc predict \
  --base Qwen/Qwen3.5-9B \
  --adapter release/adapters/qwen35_9b_glc_v4_s43 \
  --image docs/static/images/qual/chartqa_1165.jpg \
  --question "What is the difference between the two highest bars?"
```

### <img src="https://github.com/user-attachments/assets/8a9df38f-1830-4359-86cd-ed95fc3b39dd" width="28" height="28" alt="data"> Training, Consolidation & Unified Evaluation

1. **Compile Grounded Universe & Pixel-Disjoint `HeldoutProbe`:**
   ```bash
   export GLC_DATA_ROOT=/path/to/unlabeled_datasets
   glc curriculum -- build_universe /path/to/universe_v4
   glc curriculum -- build_oi_v4 /path/to/universe_v4
   ```

2. **Online Joint Proposer–Solver RL (8 GPUs per seed):**
   ```bash
   torchrun --nproc_per_node=8 experiments/methods/ours/hard_questions/v3_joint_train.py \
     --base Qwen/Qwen3.5-9B \
     --universe_dir /path/to/universe_v4 \
     --output_dir /path/to/runs/v4_train \
     --run_name v4_learned_s42 \
     --curriculum_version v4 --loss_norm dr_grpo --decision_bce 0.80 \
     --reas_gap_bonus 0.35 --k_proposals 3 --max_eval_per_rank 2 \
     --ema_decay 0.95 --ema_start_step 30 --total_steps 80 \
     --lr 5e-5 --proposer_lr 5e-5 --kl_coef 0.03 \
     --learnability_probe /path/to/universe_v4/probe_full/spec.json \
     --seed 42
   ```
   *(Add `--freeze_proposer` for the Frozen Proposer control, `--solver_label agreement_final` for Majority-Vote Agreement, or `--zero_tool` with `probe_unsup/spec.json` for strictly zero-tool programmatic self-evolution.)*

3. **Two-Stage Block-Diagonal LoRA Consolidation (`glc consolidate`):**
   ```bash
   glc consolidate \
     --stage1-adapter release/adapters/qwen35_9b_grounded_bank_s42 \
     --stage2-adapter release/adapters/qwen35_9b_joint_v4_learned_s42 \
     --output-dir /path/to/glc_v4_s42 \
     --w-stage1 0.50 --w-stage2 0.60 --w-stage2-exclusive 1.00
   ```

4. **Frozen 11-Benchmark + 16,384-Token Evaluation & Paired Bootstrap Testing:**
   ```bash
   glc evaluate -- --base Qwen/Qwen3.5-9B --adapter /path/to/adapter \
     --endpoint my_model --out /path/to/stage1 --shard 0 --shards 1
   glc evaluate -- --base Qwen/Qwen3.5-9B --adapter /path/to/adapter \
     --endpoint my_model --out /path/to/long16k \
     --redo_cutoff /path/to/stage1/my_model --max_new_tokens 16384
   glc score -- /path/to/panel my_model=/path/to/stage1/my_model:/path/to/long16k/my_model \
     --results /path/to/scores.json
   glc paired-test -- /path/to/panel base_qwen35 my_model \
     --results /path/to/scores.json --out /path/to/paired_tests.json
   ```

---

## 📚 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@misc{thawkar2026trustlearngroundedlearning,
      title={What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models},
      author={Ritesh Thawkar and Sara Ghaboura and Omkar Thawakar and Salman Khan and Fahad Shahbaz Khan and Jorma Laaksonen and Rao Muhammad Anwer},
      year={2026},
      eprint={2612.29446},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.29446},
}
```

---

## ⚖️ License

This project is licensed under the Apache-2.0 license. See the [LICENSE](LICENSE) file for details.

---

## <img src="https://github.com/user-attachments/assets/54d3d74f-38a3-4c72-abac-4866cf09a165" width="40" height="40" alt="acknowledgments"> Acknowledgments

- Detector: [RT-DETRv2](https://arxiv.org/abs/2407.17140)
- Images: [COCO](https://cocodataset.org/)
- Self-evolving baselines: [EvoLMM](https://arxiv.org/abs/2511.16672), [VisPlay](https://arxiv.org/abs/2511.15661), [MM-Zero](https://arxiv.org/abs/2603.09206), [CVPD](https://arxiv.org/abs/2608.09931), [VISE](https://arxiv.org/abs/2606.27373)

---

## <img src="https://github.com/user-attachments/assets/c3dea994-6370-4030-951b-673385d1504a" width="40" height="40" alt="contact"> Contact

- Open an issue on [GitHub](https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum/issues)
- Contact the corresponding author: [Ritesh.Thawkar@mbzuai.ac.ae](mailto:Ritesh.Thawkar@mbzuai.ac.ae)

---

<p align="center">
  <a href="https://www.ival-mbzuai.net"><img src="docs/static/images/IVAL_logo.png" width="18%" alt="IVAL"></a> &nbsp;
  <a href="https://github.com/mbzuai-oryx"><img src="docs/static/images/Oryx_logo.jpeg" width="10%" alt="Oryx"></a> &nbsp;
  <a href="https://mbzuai.ac.ae"><img src="docs/static/images/MBZUAI_Logo_EN_Blue_CMYK.jpg" width="30%" alt="MBZUAI"></a>
</p>
