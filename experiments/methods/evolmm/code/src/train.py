import warnings
warnings.filterwarnings('ignore')

import re
import shutil
import pathlib
import os
import math
import time
import json
import random
import string
import sys
import dataclasses
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Iterable
from contextlib import contextmanager
import argparse
import gc  # NEW: for CPU GC on long runs
_PROC_T0 = time.time()  # process start, for stop_after_s

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT))
from src.verified_train import append_completion

# Optional deps
try:
    from datasets import load_dataset
    HAS_DATASETS = True
except Exception:
    HAS_DATASETS = False

try:
    import wandb
    HAS_WANDB = True
except Exception:
    HAS_WANDB = False

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except Exception:
    HAS_PEFT = False

from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
    set_seed,
)

# ----------------------------
# Defaults / Helpers
# ----------------------------
DEFAULT_LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "mm_projector",
)
REPLAY_SCHEMA = 'multimodal-sampled-tokens-v1'


@dataclass(frozen=True)
class Rollout:
    text: str
    token_ids: tuple[int, ...]
    finished: bool
    inputs: dict[str, torch.Tensor]
    unforced_length: int

def clip_grad_norm_multi_device(model: nn.Module, max_norm: float):
    by_dev: Dict[torch.device, List[nn.Parameter]] = {}
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            by_dev.setdefault(p.grad.device, []).append(p)
    norms = [float(nn.utils.clip_grad_norm_(params, max_norm)) for dev, params in by_dev.items()]
    return math.sqrt(sum(n * n for n in norms))  # pre-clip total norm (clipping itself stays per device, as before)

def _safe_dtype(dtype: str):
    return torch.bfloat16 if dtype == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported() \
        else (torch.float16 if dtype == "float16" and torch.cuda.is_available() else torch.float32)

def strip_tags(text: str, tag: str) -> Optional[str]:
    lt, rt = f"<{tag}>", f"</{tag}>"
    if lt in text and rt in text:
        s = text.split(lt, 1)[1]
        s = s.split(rt, 1)[0]
        return s.strip()
    return None

def normalize_answer(ans: str) -> str:
    s = ans.strip().lower()
    s = s.replace(",", "")
    s = s.replace("\n", " ").replace("\t", " ")
    s = " ".join(s.split())
    return s.strip(string.punctuation + " ")

def majority_vote(answers: List[str]) -> Tuple[str, int]:
    counts: Dict[str, int] = {}
    for a in answers:
        counts[a] = counts.get(a, 0) + 1
    maj = max(counts.items(), key=lambda kv: kv[1])
    return maj[0], maj[1]

def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def shannon_entropy_nats(probs: List[float]) -> float:
    eps = 1e-12
    return -sum(p * math.log(max(p, eps)) for p in probs if p > 0.0)

def pre_answer_word_count(text: str) -> int:
    idx = text.lower().find("<answer>")
    pre = text if idx == -1 else text[:idx]
    return len(pre.strip().split())

def gaussian_reward(x: float, mu: float, sigma: float) -> float:
    # NEW: bounded smooth reward around target mu
    if sigma <= 0:
        return 0.0
    return math.exp(-((x - mu) ** 2) / (2.0 * sigma * sigma))


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    # Model ids
    solver_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    proposer_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"

    # Device / precision
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "bfloat16"
    device_map: str = "auto"

    # Training
    total_steps: int = 100
    batch_size: int = 1
    lr: float = 1e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    proposer_update_freq: int = 2
    kl_coef: float = 1e-3
    temp: float = 1.0
    top_p: float = 1.0
    max_new_tokens_solver: int = 128
    max_new_tokens_proposer: int = 128
    num_solver_samples: int = 5

    # Reward shaping (kept) + NEW params for Set A #1
    len_penalty_weight: float = 0.10
    len_penalty_target_words: int = 6
    # A1: solver softness exponent
    solver_soft_gamma: float = 0.7           # NEW: r = p(a)^gamma
    # A3: proposer Gaussian on entropy
    prop_entropy_mu: float = 0.90            # NEW: center for N=5
    prop_entropy_sigma: float = 0.35         # NEW: width

    # Adaptive KL
    kl_target: float = 0.02
    kl_adapt_rate: float = 0.10

    # Data / IO
    data_dir: str = "images/train"
    output_dir: str = "runs"
    save_every: int = 50
    max_checkpoints: int = 2
    include_subfolders: Optional[Tuple[str, ...]] = None

    # Optional GT evaluation:
    dataset: str = "chartqa"
    split: str = "validation"
    use_gt_eval: bool = False

    # Freezing
    freeze_vision: bool = True

    # Repro
    seed: int = 42

    # LoRA options
    use_lora_solver: bool = False
    use_lora_proposer: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = DEFAULT_LORA_TARGETS
    load_solver_adapter: Optional[str] = None
    load_proposer_adapter: Optional[str] = None
    start_step: int = 0

    # W&B options
    wandb_mode: str = "disabled"
    wandb_project: str = "sqlm"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_log_images_every: int = 0

    # OOM/fragmentation guard
    clear_cache_every: int = 25              # NEW: call empty_cache/ipc_collect every N outer steps

    # Bias-diagnosis controls (ICLR_project additions; all off by default = published EvoLMM behaviour)
    freeze_proposer: bool = False            # never update the proposer adapter (it stays at its LoRA init)
    question_bank: Optional[str] = None      # JSON list of {image_path, question, answers}; replaces the proposer
    learnability_probe: Optional[str] = None  # predeclared held-out training-distribution probe specification
    solver_label: str = "agreement"          # agreement (published) | gold (bank answers, VQA accuracy)
    solver_prompt: str = "evolmm"            # evolmm (published) | direct (21 Nov 2026, opt-in: the question plus the
                                             # benchmarks' direct line, no "do not include steps"; answer = last line)
    keep_all_checkpoints: bool = False       # auto-resume deletes only incomplete step dirs
    fix_proposer_grad: bool = False          # legacy CLI flag; updates now always keep their policy adapter active
    fix_kl_ref: bool = False                 # KL reference = the base model (with disable_adapter()); see PolicyUpdater.step
    fresh_only: bool = False                 # refuse EvoLMM auto-resume (it nests a PeftModel inside a PeftModel)
    # Adaptive reasoning (22 Nov 2026, opt-in; experiments/methods/ours/reasoning_lever/adaptive_protocol.md):
    # solver_prompt "bank" = the bank item's own full prompt; solver_label "final" = final-answer correctness by answer
    # type, reward = correct - reason_cost x reasoned, baseline = the question's group mean; forced_reason = how many of
    # the samples condition on REASON_PREFIX. Only sampled tokens enter the policy and KL losses.
    forced_reason: int = 0
    reason_cost: float = 0.0
    # reason_prefix (26 Nov 2026, opt-in; learnability/README.md): the text forced samples start with. Default = the old
    # REASON_PREFIX (unchanged behaviour). "Looking at the" is the base's own most frequent reasoning opener (2,656 of
    # 6,398 free reasoned samples in the Stage 1 logs); the old prefix has base probability ~3e-4 at the first position.
    reason_prefix: str = "Let me think step by step."
    # decision_weight (24 Nov 2026, opt-in; adaptive_protocol.md, Stage 1b): adds decision_weight x advantage x
    # -log p(first completion token) to the loss. The token-mean loss gives the first token (reason or answer now)
    # weight 1/T, so ~1/250 in a reasoned sample but ~1/3 in a direct one; this term gives it the same weight in both
    # (the control-token term of DeGRPO, Thinkless, arXiv 2505.13379, Eq. 4). 0 = unchanged.
    decision_weight: float = 0.0
    # decision_bce (25 Nov 2026, opt-in; adaptive_protocol.md, Stage 1c): the -log p term above is unbounded below on forced
    # tokens, so kinds where reasoning loses kept pushing p("Let") down at full strength (Stage 1b failed). Instead, per
    # question: y = 1 if the mean reward of the reasoning samples (forced + free reasoned) exceeds that of the free direct
    # samples (cost included), else 0 (no free direct sample: no term); add decision_bce x BCE(p, y), p = p(first token of
    # REASON_PREFIX), on forced sample 0. The push toward 0 fades as p -> 0. Needs forced_reason >= 1. 0 = unchanged.
    decision_bce: float = 0.0
    # loss_norm (27 Nov 2026, opt-in; learnability/README.md, Phase B amendment): "mean" = released loss, advantage x the
    # token-MEAN CE (+ beta x token-mean KL), which gives each token of a T-token sample weight 1/T, so the opener of a
    # correct 150-token reasoned answer gets ~1/150 of the push a 1-token direct answer gets. "sum" = Dr. GRPO
    # (arXiv 2503.20783): token SUM of both terms divided by the constant loss_norm_const, i.e. the plain policy gradient
    # of log p(sequence). The KL coefficient still adapts on the per-token mean KL. "mean" = unchanged.
    loss_norm: str = "mean"
    loss_norm_const: float = 64.0
    # stop_after_s (27 Nov 2026, opt-in): once this many seconds have passed since the process started, save a complete
    # checkpoint after the current step and exit, so a run split over time-limited jobs (dev-g: 3 h) resumes with at most
    # one step lost (RESUME=1 in train_bank.sh). 0 = off (unchanged).
    stop_after_s: float = 0.0
    resume_latest: bool = False  # legacy CLI flag; auto-resume now always takes the newest complete checkpoint
    # group_update (27 Nov 2026, opt-in; learnability/README.md, Phase B amendment 2): the released solver update takes one
    # AdamW step per SAMPLE, each clipped to grad_clip. Per-sample norms are ~0.2-120 (median 22-121 for 1-token answers
    # under the mean loss; 80-92% clipped in Phase B job 1), so clipping erases the advantage size: +0.125 and -0.875 push
    # equally hard, the group-mean baseline no longer cancels, and the update reinforces whatever the majority did.
    # group_update accumulates the group's gradients (each sample's loss / n) and takes ONE clipped step per question,
    # as in GRPO. False = unchanged.
    group_update: bool = False
    # skip_zero_var (27 Nov 2026, opt-in; AGENTS.md standing rule; DAPO dynamic sampling): with the group-mean baseline a
    # question whose samples all got the same reward has zero advantage everywhere. Skip its reward gradient and
    # omit the update entirely when there is also no KL term.
    skip_zero_var: bool = False
    # phrase_max_words (2 Dec 2026, opt-in): when > 0 and answer_type == "text" (single word/phrase prompt), require
    # len(completion.split()) <= phrase_max_words to earn credit. Prevents verbose paragraph drift onto ChartQA/A-OKVQA
    # while leaving letter/number/yesno tasks completely free to reason. 0 = unchanged.
    phrase_max_words: int = 0


# ----------------------------
# Data loader (root -> subfolders -> images)
# ----------------------------
class ImagePool:
    DEFAULT_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.paths: List[str] = []

        root = os.path.abspath(cfg.data_dir)
        if not os.path.isdir(root):
            raise RuntimeError(f"[ImagePool] data_dir not found: {root}")

        # Determine which FIRST-LEVEL subfolders to scan
        if cfg.include_subfolders:
            # Exact-name filter
            chosen = []
            for name in cfg.include_subfolders:
                sub = os.path.join(root, name)
                if os.path.isdir(sub):
                    chosen.append((name, sub))
                else:
                    print(f"[ImagePool] WARNING: requested subfolder not found: {name}")
        else:
            # All first-level subfolders (skip hidden)
            chosen = []
            for name in sorted(os.listdir(root)):
                sub = os.path.join(root, name)
                if os.path.isdir(sub) and not name.startswith("."):
                    chosen.append((name, sub))

        # Fallback: if no subfolders matched, still look directly under root (just in case)
        if not chosen:
            print(f"[ImagePool] NOTE: No subfolders selected/found under {root}; "
                  f"falling back to scanning images directly under root.")
            chosen = [("", root)]

        # Walk each chosen subfolder recursively and collect images
        def _is_img(fn: str) -> bool:
            fnl = fn.lower()
            return fnl.endswith(self.DEFAULT_EXTS) and not os.path.basename(fnl).startswith(".")

        for sub_name, sub_path in chosen:
            for r, _dirs, files in os.walk(sub_path):
                for fn in files:
                    if _is_img(fn):
                        full = os.path.join(r, fn)
                        self.paths.append(full)

        if not self.paths:
            raise RuntimeError(f"[ImagePool] No images found under: {root} (subfolders={ [n for n,_ in chosen] })")

        self.paths.sort()
        print(f"[ImagePool] Found {len(self.paths)} images under: {root} "
              f"(subfolders={ [n for n,_ in chosen] })")

        # Deterministic permutation using cfg.seed
        self.indices = list(range(len(self.paths)))
        rnd = random.Random(cfg.seed)
        rnd.shuffle(self.indices)

        # Keep root to compute subfolder/relative path in meta
        self._root = root

    def __len__(self) -> int:
        return len(self.paths)

    def _build_meta(self, p: str) -> dict:
        # First-level subfolder name (relative to root)
        rel = os.path.relpath(p, self._root)
        parts = rel.split(os.sep)
        subfolder = parts[0] if len(parts) > 1 else ""
        return {
            "dataset": "folder",
            "split": "train",
            "path": p,                   # absolute path
            "rel_path": rel,             # path relative to root (includes subfolder)
            "subfolder": subfolder,      # first-level subfolder name
        }

    def sample(self) -> Tuple[Image.Image, dict]:
        p = random.choice(self.paths)
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            return self.sample()
        meta = self._build_meta(p)
        return img, meta

    # Deterministic sample by outer loop iteration (1-based 'iter_no' = step)
    def sample_by_iter(self, iter_no: int) -> Tuple[Image.Image, dict]:
        idx = self.indices[(max(1, int(iter_no)) - 1) % len(self.paths)]
        p = self.paths[idx]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            # If corrupted, fall back to next entry deterministically
            return self.sample_by_iter(iter_no + 1)
        meta = self._build_meta(p)
        return img, meta


class QuestionBank:
    """Fixed questions and bank-supplied answers in a deterministic seeded order."""
    def __init__(self, cfg: Config):
        with open(cfg.question_bank) as f:
            self.items = json.load(f)
        assert self.items and all({"image_path", "question", "answers"} <= set(it) for it in self.items)
        self.indices = list(range(len(self.items)))
        random.Random(cfg.seed).shuffle(self.indices)
        print(f"[QuestionBank] {len(self.items)} questions from {cfg.question_bank}")

    def sample_by_iter(self, iter_no: int):
        it = self.items[self.indices[(max(1, int(iter_no)) - 1) % len(self.items)]]
        img = Image.open(it["image_path"]).convert("RGB")
        return img, {"dataset": "bank", "split": "train", "path": it["image_path"], "qid": it.get("qid"),
                     "question": it["question"], "answers": list(it["answers"]),
                     "answer_type": it.get("answer_type"), "kind": it.get("kind")}


_VQA_NUM = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
def vqa_norm(ans: str) -> str:
    s = ans.lower().replace("\n", " ").replace("\t", " ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    words = [_VQA_NUM.get(w, w) for w in s.split() if w not in ("a", "an", "the")]
    return " ".join(words)

def vqa_accuracy(ans: str, gold: List[str]) -> float:
    """Standard VQA accuracy min(#annotators giving this answer / 3, 1), after VQA-style normalisation."""
    a = vqa_norm(ans)
    return min(1.0, sum(vqa_norm(g) == a for g in gold) / 3.0)


REASON_PREFIX = "Let me think step by step."
_FINAL_TOOLS = None


def _final_tools():
    """score_final.segment (the frozen final-answer rule) and the pinned lmms-eval letter extractor, loaded from file."""
    global _FINAL_TOOLS
    if _FINAL_TOOLS is None:
        import importlib.util
        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod); return mod
        import hashlib
        common = PROJECT / "experiments/methods/common"
        sf = load("score_final_rule", common / "score_final.py")
        mcq = common / "pinned/mcq_extract.py"  # copy of the pinned lmms-eval 14b9c079 file
        with open(mcq, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == \
                "de9e4d6cb162ac2b94c5df5c062df125c4b776ba5a4711aa8f02ae9886feee0a", "pinned mcq_extract.py changed"
        _FINAL_TOOLS = (sf.segment, load("pinned_mcq_extract", mcq).extract_mcq_answer)
    return _FINAL_TOOLS


def _yes_no(text):  # = score_quick_bench.yes_no (POPE / HallusionBench)
    m = re.match(r"\s*([A-Za-z]+)", text or "")
    w = m.group(1).lower() if m else ""
    return w if w in ("yes", "no") else ""


def _number(text):  # = score_quick_bench.number (MathVista)
    m = re.search(r"-?\d[\d,]*\.?\d*|-?\.\d+", (text or "").replace("\u2212", "-"))
    try:
        return float(m.group(0).replace(",", "")) if m else None
    except ValueError:
        return None


def extract_final_value(text: str, answer_type: str) -> str:
    """Extract canonical final answer string under the frozen final-answer rule (for matched agreement_final)."""
    segment, extract = _final_tools()
    seg = segment(text)
    if answer_type == "letter":
        return extract(seg, choices=list("ABCD")) or extract(text, choices=list("ABCD")) or ""
    if answer_type in ("number", "chart_num_text"):
        if answer_type == "chart_num_text" and "%" in (seg or ""):
            return ""
        v = _number(seg); v = _number(text) if (v is None and answer_type == "number") else v
        if v is None:
            return ""
        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4g}"
    if answer_type == "yesno":
        return _yes_no(seg) or _yes_no(text) or ""
    return vqa_norm(seg or text)


def _numeric_match(got: float | None, gold_str: str) -> bool:
    if got is None:
        return False
    g = float(gold_str)
    if "." in str(gold_str):
        return abs(got - g) <= max(1e-3, 0.015 * abs(g))
    return abs(got - g) < 1e-4


def final_answer_check(text: str, answer_type: str, gold: str, phrase_max_words: int = 0) -> Tuple[float, bool]:
    """(correct, reasoned) under the final-answer rule: the final segment is read when the type's parser finds an answer
    in it, else the full text. reasoned = the completion has 10 or more words (direct answers have 1-5)."""
    segment, extract = _final_tools()
    seg = segment(text)
    n_words = len(text.split())
    if answer_type == "letter":
        got = extract(seg, choices=list("ABCD")) or extract(text, choices=list("ABCD")) or ""
        ok = got == gold
    elif answer_type == "number":
        seg_s = (seg or "").strip()
        if "%" in seg_s and "%" not in str(gold):
            ok = False
        else:
            v = _number(seg); v = _number(text) if v is None else v
            ok = _numeric_match(v, gold)
    elif answer_type == "chart_num_text":
        # Real-chart numeric query using the standard short-phrase prompt: permits arithmetic reasoning before the
        # final line, provided the extracted final segment is concise (<= 6 words), free of spurious '%' signs,
        # and numerically accurate.
        seg_s = (seg or "").strip()
        v = _number(seg_s)
        has_bad_pct = ("%" in seg_s) and ("%" not in str(gold))
        ok = (not has_bad_pct) and len(seg_s.split()) <= 6 and _numeric_match(v, gold)
    elif answer_type == "yesno":
        ok = (_yes_no(seg) or _yes_no(text)) == gold
    else:
        ok = vqa_norm(seg or text) == vqa_norm(gold)
        if phrase_max_words > 0 and n_words > phrase_max_words:
            ok = False
    return float(ok), n_words >= 10


def score_final_rollout(rollout: Rollout, answer_type: str, gold: str, phrase_max_words: int = 0) -> Tuple[float, bool]:
    correct, reasoned = final_answer_check(rollout.text, answer_type, gold, phrase_max_words=phrase_max_words)
    return correct if rollout.finished else 0.0, reasoned


# ----------------------------
# Prompt templates
# ----------------------------
def build_proposer_prompt(meta: dict) -> str:
    prompt = f"""
                You are a Question Proposer.
                Given the IMAGE, generate **one** short-answer question
                that can be answered from the image alone (no external knowledge). Avoid ambiguity, avoid
                trivia, and avoid overly simple counting if possible.
                Rules:
                - Output exactly in XML with two tags:
                  <question> ... </question>
                  <rationale>Briefly explain why this question is non-trivial but solvable.</rationale>
                - Do NOT include the answer.
                - Keep the question 1–2 sentences, clear and specific.
                - If numeric, make sure units/context are clear.
                Only output the two XML tags, nothing else.
              """
    return prompt.strip()

DIRECT_LINE = "Answer the question using a single word or short phrase."


def build_solver_prompt(question_text: str, style: str = "evolmm") -> str:
    if style == "direct":
        return f"{question_text}\n{DIRECT_LINE}"
    prompt = f"""
                You are a precise Vision-Language Solver.
                Task: Answer the user's question using ONLY the provided IMAGE.
                - Think briefly, then provide a short final answer (number/word/phrase).
                - Wrap ONLY the final answer in <answer>...</answer>.
                - Do not include steps, just the final answer in the tag.
                Question: {question_text}
              """
    return prompt.strip()


# ----------------------------
# VLM core (shared backbone + adapters)  — (unchanged logic)
# ----------------------------
class VLMCore:
    def __init__(self, model_name: str, device: str, dtype: str, cfg: Config,
                 *, apply_lora: bool = False, make_adapters: Optional[List[str]] = None):
        self.device = device
        self.dtype = _safe_dtype(dtype)
        self.model_name = model_name
        self.cfg = cfg

        

        print(f"[Load] {model_name} on {device} ({self.dtype}), device_map={cfg.device_map}")
        self.model: PreTrainedModel = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
            device_map=cfg.device_map,
            # attn_implementation="flash_attention_2"
        )

        self.processor = AutoProcessor.from_pretrained(model_name)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        except Exception:
            self.tokenizer = getattr(self.processor, "tokenizer", None)

        if self.cfg.freeze_vision:
            for n, p in self.model.named_parameters():
                if "vision" in n.lower():
                    p.requires_grad_(False)

        self.is_lora = False
        self.adapter_names: List[str] = []

        def _apply_or_load_lora(adapter_name: str, load_path: Optional[str]):
            nonlocal targets
            if not HAS_PEFT:
                print("[LoRA] peft not installed; continuing without LoRA.")
                return False
            if load_path:
                # Resume (26 Nov 2026 fix): the released code wrapped the loaded adapter in a second PeftModel and loaded
                # it frozen (PeftModel.from_pretrained defaults to is_trainable=False). Now the adapter is built exactly
                # as in a fresh run, then filled with the saved weights, checked for exact equality.
                from peft import LoraConfig, get_peft_model, TaskType, set_peft_model_state_dict
                from safetensors.torch import load_file
                lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha,
                                  lora_dropout=self.cfg.lora_dropout, target_modules=targets)
                if not hasattr(self.model, "peft_config"):
                    self.model = get_peft_model(self.model, lcfg, adapter_name=adapter_name)
                else:
                    self.model.add_adapter(adapter_name, lcfg)
                f = os.path.join(load_path, "adapter_model.safetensors") if adapter_name == "default" else \
                    os.path.join(load_path, adapter_name, "adapter_model.safetensors")
                assert os.path.isfile(f), f"[Resume] missing {f}"
                sd = load_file(f)
                res = set_peft_model_state_dict(self.model, sd, adapter_name=adapter_name)
                assert not getattr(res, "unexpected_keys", []), f"[Resume] unexpected keys in {f}: {res.unexpected_keys[:3]}"
                mine = {n: p for n, p in self.model.named_parameters() if f".{adapter_name}." in n and "lora_" in n}
                assert len(mine) == len(sd), f"[Resume] {adapter_name}: {len(mine)} params vs {len(sd)} saved"
                for k, v in sd.items():
                    n = k.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight").replace(".lora_B.weight", f".lora_B.{adapter_name}.weight")
                    assert n in mine and torch.equal(mine[n].detach().cpu(), v.to(mine[n].dtype)), f"[Resume] {n} not restored"
                    assert mine[n].requires_grad or adapter_name != "default", f"[Resume] {n} frozen"
                print(f"[Resume] adapter {adapter_name}: {len(sd)} tensors restored exactly from {f}")
                self.adapter_names.append(adapter_name)
                return True
            else:
                from peft import LoraConfig, get_peft_model, TaskType
                lcfg = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha,
                    lora_dropout=self.cfg.lora_dropout, target_modules=targets,
                )
                if not hasattr(self.model, "peft_config"):
                    self.model = get_peft_model(self.model, lcfg)
                    self.adapter_names.append(adapter_name)
                    return True
                else:
                    try:
                        self.model.add_adapter(adapter_name, lcfg)
                        self.adapter_names.append(adapter_name)
                        return True
                    except Exception:
                        return False

        if apply_lora:
            targets = list(getattr(self.cfg, "lora_target_modules", DEFAULT_LORA_TARGETS))
            loaded_any = False
            loaded_any |= _apply_or_load_lora("default", getattr(self.cfg, "load_solver_adapter", None))
            if make_adapters:
                for name in make_adapters:
                    if name == "proposer":
                        loaded_any |= _apply_or_load_lora("proposer", getattr(self.cfg, "load_proposer_adapter", None))
                    elif name != "default":
                        loaded_any |= _apply_or_load_lora(name, None)
            if loaded_any:
                for n, p in self.model.named_parameters():
                    if "lora_" in n.lower():
                        p.requires_grad_(True)
                    else:
                        p.requires_grad_(False)
                self.is_lora = True
                try:
                    self.model.print_trainable_parameters()
                except Exception:
                    pass

        self.primary_device = self._infer_primary_device()
        self.device = self.primary_device

        dm = cfg.device_map
        if (dm is None) or (isinstance(dm, str) and dm.lower() == "cpu"):
            self.model.to(self.primary_device)

        self.model.eval()

    def _infer_primary_device(self) -> torch.device:
        dm = getattr(self.model, "hf_device_map", None)
        if isinstance(dm, dict):
            cuda_devs = [d for d in dm.values() if isinstance(d, str) and d.startswith("cuda")]
            if cuda_devs:
                try:
                    idx = min(int(d.split(":")[1]) for d in cuda_devs)
                    return torch.device(f"cuda:{idx}")
                except Exception:
                    pass
        try:
            return torch.device(self.cfg.device)
        except Exception:
            return torch.device("cpu")

    @contextmanager
    def use_adapter(self, name: Optional[str]):
        if name is None:
            if self.is_lora:
                with self.model.disable_adapter():
                    yield
            else:
                yield
            return
        prev = self.model.active_adapter
        self.model.set_adapter(name)
        try:
            yield
        finally:
            self.model.set_adapter(prev)

    def _render_chat(self, image: Image.Image, prompt: str, add_generation_prompt: bool) -> str:
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }]
        options = {'enable_thinking': False} if self.model.config.model_type == 'qwen3_5' else {}
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **options
        )
        return chat_text

    def encode_prompt(self, image: Image.Image, prompt: str) -> dict[str, torch.Tensor]:
        chat = self._render_chat(image, prompt, add_generation_prompt=True)
        return dict(self.processor(text=chat, images=[image], return_tensors="pt").to(self.primary_device))

    def completion_logits(self, batch: dict[str, torch.Tensor], start: int) -> torch.Tensor:
        if self.model.config.model_type == 'qwen3_5':
            # Qwen3.5 has a large vocabulary. Avoid materializing the image and prompt logits.
            keep = batch['input_ids'].shape[1] - start
            return self.model(**batch, use_cache=False, logits_to_keep=keep).logits[:, :-1]
        return self.model(**batch, use_cache=False).logits[:, start:-1]

    @torch.no_grad()
    def rollouts(self, adapter: Optional[str], image: Image.Image, prompt: str, n: int,
                 max_new_tokens: int = 128, temperature: float = 1.0, top_p: float = 1.0,
                 prefix: str = "", *, sample: bool = True) -> list[Rollout]:
        if n <= 0:
            return []
        tok = self.tokenizer or self.processor.tokenizer
        inputs = self.encode_prompt(image, prompt)
        unforced_length = inputs["input_ids"].shape[1]
        if prefix:
            inputs = append_completion(inputs, tok.encode(prefix, add_special_tokens=False), torch)
        eos = self.model.generation_config.eos_token_id
        eos = tok.eos_token_id if eos is None else eos
        eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
        if not eos_ids:
            raise ValueError("Generation requires an end-of-sequence token")
        decoding = dict(temperature=temperature, top_p=top_p, top_k=0) if sample else {}
        self.model.eval()
        with self.use_adapter(adapter):
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=sample, num_return_sequences=n,
                eos_token_id=eos, pad_token_id=tok.eos_token_id, **decoding,
            )
        if out.shape[0] != n:
            raise RuntimeError(f"Expected {n} rollouts, got {out.shape[0]}")
        results = []
        for row in out[:, inputs["input_ids"].shape[1]:].tolist():
            stop = next((i for i, token in enumerate(row) if token in eos_ids), None)
            tokens = tuple(row if stop is None else row[:stop + 1])
            text = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append(Rollout((prefix + text).strip(), tokens, stop is not None, inputs, unforced_length))
        return results

    def generate_n(self, adapter: Optional[str], image: Image.Image, prompt: str, n: int,
                   max_new_tokens: int = 128, temperature: float = 1.0, top_p: float = 1.0, prefix: str = "") -> List[str]:
        return [r.text for r in self.rollouts(adapter, image, prompt, n, max_new_tokens, temperature, top_p, prefix)]

    def generate(self, adapter: Optional[str], image: Image.Image, prompt: str,
                 max_new_tokens: int = 128, temperature: float = 1.0, top_p: float = 1.0, prefix: str = "") -> str:
        return self.generate_n(adapter, image, prompt, 1, max_new_tokens, temperature, top_p, prefix)[0]

    @torch.no_grad()
    def logprob_of_completion(self, adapter: Optional[str], image: Image.Image, prompt: str, completion: str) -> float:
        tokens = (self.tokenizer or self.processor.tokenizer).encode(completion, add_special_tokens=False)
        if not tokens:
            return 0.0
        self.model.eval()
        batch = append_completion(self.encode_prompt(image, prompt), tokens, torch)
        with self.use_adapter(adapter):
            logits = self.completion_logits(batch, batch['input_ids'].shape[1] - len(tokens) - 1)
        targets = batch["input_ids"][:, -len(tokens):].to(logits.device)
        return -float(F.cross_entropy(logits.float().flatten(0, 1), targets.flatten()))


# Thin role wrapper
class VLMRole:
    def __init__(self, core: VLMCore, adapter_name: Optional[str]):
        self.core = core
        self.adapter_name = adapter_name
        self.device = core.device
        self.processor = core.processor
        self.tokenizer = core.tokenizer
        self.model = core.model
    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 128,
                 temperature: float = 1.0, top_p: float = 1.0, prefix: str = "") -> str:
        return self.core.generate(self.adapter_name, image, prompt, max_new_tokens, temperature, top_p, prefix)
    def logprob_of_completion(self, image: Image.Image, prompt: str, completion: str) -> float:
        return self.core.logprob_of_completion(self.adapter_name, image, prompt, completion)


# ----------------------------
# REINFORCE updater with token-level KL + Adaptive β
# ----------------------------
class PolicyUpdater:
    def __init__(self, policy: VLMRole, ref_policy: VLMRole, cfg: Config, *, adapter_name: Optional[str] = None):
        self.policy = policy
        self.ref_policy = ref_policy
        self.cfg = cfg
        self.kl_coef = cfg.kl_coef
        self._step = 0
        params = self._collect_trainable_params(self.policy.core.model, adapter_name)
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    @staticmethod
    def _collect_trainable_params(model: torch.nn.Module, adapter_name: Optional[str]) -> Iterable[nn.Parameter]:
        found, selected = False, []
        for n, p in model.named_parameters():
            if p.requires_grad:
                if adapter_name is not None and f".{adapter_name}." in n:
                    selected.append(p); found = True
        if found: return selected
        return [p for p in model.parameters() if p.requires_grad]

    def _adapt_beta(self, kl_val: float):
        if self.cfg.kl_adapt_rate and self.kl_coef > 0:
            target = max(self.cfg.kl_target, 1e-8)
            log_beta = math.log(self.kl_coef) + self.cfg.kl_adapt_rate * (kl_val - target) / target
            self.kl_coef = math.exp(min(max(log_beta, math.log(1e-8)), math.log(1e2)))

    @property
    def uses_kl(self) -> bool:
        return self.cfg.fix_kl_ref and self.kl_coef > 0

    def step(self, image: Image.Image, prompt: str, completion: str | Rollout, reward: float, baseline: float = 0.0,
             decision_target: Optional[float] = None, group_pos: Optional[Tuple[int, int]] = None,
             *, accum_only: bool = False) -> dict:
        core = self.policy.core
        self._step += 1
        position, count = group_pos if self.cfg.group_update and group_pos is not None else (0, 1)
        if not accum_only and position == 0:
            self.opt.zero_grad(set_to_none=True)
            self._group_kl_sum = 0.0
            self._group_kl_count = 0

        if isinstance(completion, Rollout):
            inputs = completion.inputs
            tokens = completion.token_ids
            unforced_length = completion.unforced_length
        else:
            # Text is supported for explicitly supplied completions, such as qualification fixtures.
            tokens = (core.tokenizer or core.processor.tokenizer).encode(completion, add_special_tokens=False)
            inputs = core.encode_prompt(image, prompt) if tokens else None
            unforced_length = inputs["input_ids"].shape[1] if inputs is not None else 0

        advantage = float(reward - baseline)
        beta_before = self.kl_coef
        ce_value = kl_value = loss_value = 0.0
        lp_first = norm = None
        core.model.eval()
        with core.use_adapter(self.policy.adapter_name):
            if tokens:
                batch = append_completion(inputs, tokens, torch)
                sampled_start = inputs["input_ids"].shape[1] - 1
                first = unforced_length - 1 if self.cfg.solver_label in ("final", "agreement_final") else sampled_start
                offset = sampled_start - first
                logits = core.completion_logits(batch, first)
                logp = F.log_softmax(logits[:, offset:], dim=-1, dtype=torch.float32)
                targets = batch["input_ids"][:, sampled_start + 1:].to(logp.device)
                ce = -logp.gather(-1, targets.unsqueeze(-1)).mean()
                kl = None
                if self.uses_kl:
                    ref = self.ref_policy.core
                    ref.model.eval()
                    with torch.no_grad(), ref.use_adapter(self.ref_policy.adapter_name):
                        ref_batch = {key: value.to(ref.primary_device) for key, value in batch.items()}
                        ref_logits = ref.completion_logits(ref_batch, sampled_start)
                        log_ref = F.log_softmax(ref_logits, dim=-1, dtype=torch.float32).to(logp.device)
                    kl = (logp.exp() * (logp - log_ref)).sum(-1).mean()
                    kl_value = float(kl.detach())
                    if not accum_only:
                        self._group_kl_sum += kl_value
                        self._group_kl_count += 1
                if self.cfg.loss_norm == "v3":
                    pg_scale = max(8.0, min(float(len(tokens)), 96.0)) / 32.0
                    loss = (advantage * ce) * pg_scale + (beta_before * kl if kl is not None else 0.0)
                elif self.cfg.loss_norm == "dr_grpo":
                    # Exact Dr. GRPO constant-denominator policy loss (1/64 per token up to 256 tokens -> zero
                    # short-answer gradient bias) paired with pure token-mean KL regularization.
                    pg_scale = min(float(len(tokens)), 256.0) / 64.0
                    loss = (advantage * ce) * pg_scale + (beta_before * kl if kl is not None else 0.0)
                else:
                    loss = advantage * ce + (beta_before * kl if kl is not None else 0.0)
                    if self.cfg.loss_norm == "sum":
                        loss = loss * len(tokens) / self.cfg.loss_norm_const
                    elif self.cfg.loss_norm != "mean":
                        raise ValueError(f"loss_norm {self.cfg.loss_norm!r}")
                if self.cfg.solver_label in ("final", "agreement_final"):
                    # The optional decision loss uses the first token after the unforced prompt.
                    # In a forced rollout that token is supplied by the caller, outside the policy loss.
                    if offset == 0:
                        lp0 = logp[0, 0, targets[0, 0]]
                    else:
                        first_token = batch["input_ids"][0, unforced_length].to(logits.device)
                        lp0 = F.log_softmax(logits[0, 0], dim=-1, dtype=torch.float32)[first_token]
                    lp_first = float(lp0.detach())
                    if self.cfg.decision_weight:
                        loss = loss - self.cfg.decision_weight * advantage * lp0
                    if decision_target is not None:
                        log_not_p = torch.log1p(-lp0.exp().clamp(max=1 - 1e-6))
                        loss = loss - self.cfg.decision_bce * (decision_target * lp0 + (1 - decision_target) * log_not_p)
                ce_value = float(ce.detach())
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise FloatingPointError("Non-finite policy loss")
                (loss / count).backward()

            if not accum_only and position == count - 1:
                if any(p.grad is not None for g in self.opt.param_groups for p in g["params"]):
                    norm = clip_grad_norm_multi_device(core.model, self.cfg.grad_clip)
                    if not math.isfinite(norm):
                        raise FloatingPointError("Non-finite policy gradient")
                    self.opt.step()
                elif count > 1:
                    norm = 0.0
                self.opt.zero_grad(set_to_none=True)
                if self._group_kl_count:
                    self._adapt_beta(self._group_kl_sum / self._group_kl_count)

        if torch.cuda.is_available() and self.cfg.clear_cache_every > 0 and self._step % self.cfg.clear_cache_every == 0:
            torch.cuda.empty_cache()

        return dict(ce_loss=ce_value, kl_loss=kl_value, advantage=advantage, kl_coef_before=beta_before,
                    kl_coef_after=self.kl_coef, loss_total=loss_value, lp_first=lp_first, grad_norm=norm)


# ----------------------------
# Training loop
# ----------------------------
class SQLM_VLM_Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_seed(cfg.seed)
        random.seed(cfg.seed)

        share_backbone = (cfg.use_lora_solver and cfg.use_lora_proposer
                          and (cfg.solver_model_name == cfg.proposer_model_name))
        if share_backbone:
            print("[Models] Shared backbone with two adapters (solver=default, proposer=proposer).")
            core = VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg,
                           apply_lora=True, make_adapters=["proposer"])
            self.solver = VLMRole(core, adapter_name="default")
            self.proposer = VLMRole(core, adapter_name="proposer")
            self.solver_ref = VLMRole(core, adapter_name=None)
            self.proposer_ref = VLMRole(core, adapter_name=None)
        else:
            print("[Models] Separate backbones (and frozen refs).")
            solver_core = VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg, apply_lora=cfg.use_lora_solver)
            proposer_core = VLMCore(cfg.proposer_model_name, cfg.device, cfg.dtype, cfg, apply_lora=cfg.use_lora_proposer)
            self.solver = VLMRole(solver_core, adapter_name=("default" if solver_core.is_lora else None))
            self.proposer = VLMRole(proposer_core, adapter_name=("default" if proposer_core.is_lora else None))
            self.solver_ref = VLMRole(VLMCore(cfg.solver_model_name, cfg.device, cfg.dtype, cfg, apply_lora=False), adapter_name=None)
            self.proposer_ref = VLMRole(VLMCore(cfg.proposer_model_name, cfg.device, cfg.dtype, cfg, apply_lora=False), adapter_name=None)

        print("=" * 50)
        self.solver_updater = PolicyUpdater(self.solver, self.solver_ref, cfg, adapter_name=self.solver.adapter_name)
        self.proposer_updater = PolicyUpdater(self.proposer, self.proposer_ref, cfg, adapter_name=self.proposer.adapter_name)
        self.pool = ImagePool(cfg)
        self.bank = QuestionBank(cfg) if cfg.question_bank else None
        assert cfg.num_solver_samples > 0
        assert cfg.solver_label in ("agreement", "gold", "final", "agreement_final") and (cfg.solver_label == "agreement" or self.bank is not None)
        assert cfg.solver_label not in ("final", "agreement_final") or (cfg.solver_prompt == "bank" and 0 <= cfg.forced_reason <= cfg.num_solver_samples)
        assert not cfg.decision_bce or (cfg.solver_label in ("final", "agreement_final") and cfg.forced_reason >= 1)
        if cfg.learnability_probe and cfg.solver_label not in ("final", "agreement_final"):
            raise ValueError("--learnability_probe requires the fixed-bank final-answer training path")

        self.solver_baseline = 0.0
        self.proposer_baseline = 0.0
        self.momentum = 0.9

        # Compute a stable run_dir once (shared with saver)
        self.run_name = cfg.wandb_run_name or f"{pathlib.Path(cfg.solver_model_name).name}_{int(time.time())}"
        self.run_dir = os.path.join(cfg.output_dir, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        # === NEW: resume training state (optimizers, β, baselines, RNG) ===
        resume_dir = getattr(cfg, "_resume_dir", None)
        if resume_dir and os.path.isdir(resume_dir):
            state_path = os.path.join(resume_dir, "trainer_state.pt")
            if os.path.isfile(state_path):
                try:
                    state = torch.load(state_path, map_location="cpu", weights_only=False)  # own file; holds Python RNG state
                    if state.get("learnability_probe") != self._probe_spec_hash():
                        raise ValueError("learnability probe specification changed on resume")
                    # Optimizers
                    if "solver_opt" in state:
                        self.solver_updater.opt.load_state_dict(state["solver_opt"])
                    if "proposer_opt" in state:
                        self.proposer_updater.opt.load_state_dict(state["proposer_opt"])
                    # KL β
                    if "solver_kl_coef" in state:
                        self.solver_updater.kl_coef = float(state["solver_kl_coef"])
                    if "proposer_kl_coef" in state:
                        self.proposer_updater.kl_coef = float(state["proposer_kl_coef"])
                    # Baselines
                    self.solver_baseline = float(state.get("solver_baseline", 0.0))
                    self.proposer_baseline = float(state.get("proposer_baseline", 0.0))
                    # Updater internal step counters
                    self.solver_updater._step = int(state.get("solver_updater_step", cfg.start_step))
                    self.proposer_updater._step = int(state.get("proposer_updater_step", cfg.start_step))
                    # RNG states
                    if "py_random_state" in state:
                        random.setstate(state["py_random_state"])
                    if "torch_rng_state" in state:
                        torch.set_rng_state(state["torch_rng_state"])
                    if torch.cuda.is_available() and ("torch_cuda_rng_state_all" in state):
                        try:
                            torch.cuda.set_rng_state_all(state["torch_cuda_rng_state_all"])
                        except Exception:
                            pass
                    print(f"[Resume] Loaded trainer state from: {state_path}")
                except Exception as e:  # 26 Nov 2026: fail closed (a resumed run without its state is a different run)
                    raise SystemExit(f"[Resume] failed to load trainer state {state_path}: {e}")
            else:
                raise SystemExit(f"[Resume] {state_path} missing")

        self.wandb_run = None
        if HAS_WANDB and cfg.wandb_mode != "disabled":
            run_name = cfg.wandb_run_name or f"sqlm_vlm_{int(time.time())}"
            self.wandb_run = wandb.init(
                project=cfg.wandb_project, entity=cfg.wandb_entity,
                name=run_name, mode=cfg.wandb_mode, config=dataclasses.asdict(cfg),
            )
            try: wandb.watch(self.solver.core.model, log="gradients", log_freq=100)
            except Exception: pass

    def _append_iter_log(self, record: Dict[str, object]):
        """NEW: Append a one-line JSON record per iteration for auditability."""
        try:
            log_path = os.path.join(self.run_dir, "iter_log.jsonl")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[IterLog] WARNING: failed to append log: {e}")

    def _probe_spec_hash(self):
        if self.cfg.learnability_probe:
            from src.verified_train import sha
            return sha(self.cfg.learnability_probe)

    def _save_checkpoint(self, step: int):
        """Save adapters (if using LoRA) or full weights, plus tokenizer/processor, then prune to last K.
           NEW: also save optimizer states, KL β, baselines, RNG to trainer_state.pt
        """
        cfg = self.cfg

        # Each experiment under: runs/<wandb_run_name or fallback>/step_<NNNNN>/
        run_dir = self.run_dir
        os.makedirs(run_dir, exist_ok=True)

        # Atomic write: save to tmp then rename to final step dir
        final_dir = os.path.join(run_dir, f"step_{step:05d}")
        tmp_dir = final_dir + ".tmp"
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)

        def _save_core(core: VLMCore, subdir: str):
            sub = os.path.join(tmp_dir, subdir)
            os.makedirs(sub, exist_ok=True)

            # Save tokenizer/processor
            try:
                if core.tokenizer is not None:
                    core.tokenizer.save_pretrained(sub)
            except Exception:
                pass
            try:
                if core.processor is not None:
                    core.processor.save_pretrained(sub)
            except Exception:
                pass

            # Save adapters or full model
            try:
                if core.is_lora:
                    # Save ALL adapters on this model (solver/proposer if shared)
                    core.model.save_pretrained(sub, save_adapter=True)
                else:
                    core.model.save_pretrained(sub)
            except Exception:
                # Fallback: raw state_dict
                torch.save(core.model.state_dict(), os.path.join(sub, "pytorch_model.bin"))

            # Metadata
            meta = {
                "replay_schema": REPLAY_SCHEMA,
                "model_name": core.model_name,
                "is_lora": core.is_lora,
                "adapter_names": getattr(core, "adapter_names", []),
                "device_map": cfg.device_map,
                "dtype": str(core.dtype),
                "step": step,
                "time": int(time.time()),
            }
            with open(os.path.join(sub, "checkpoint_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)

        # Save solver / proposer cores
        _save_core(self.solver.core, "solver")
        if self.proposer.core is not self.solver.core:
            _save_core(self.proposer.core, "proposer")
        else:
            # Shared backbone marker (optional)
            with open(os.path.join(tmp_dir, "SHARED_BACKBONE.txt"), "w") as f:
                f.write("Adapters 'default'(solver) and 'proposer' are in this checkpoint.\n")

        # === NEW: Save trainer state (optimizers, KL β, baselines, RNG) ===
        trainer_state = {
            "step": step,
            "learnability_probe": self._probe_spec_hash(),
            "solver_opt": self.solver_updater.opt.state_dict(),
            "proposer_opt": self.proposer_updater.opt.state_dict(),
            "solver_kl_coef": float(self.solver_updater.kl_coef),
            "proposer_kl_coef": float(self.proposer_updater.kl_coef),
            "solver_baseline": float(self.solver_baseline),
            "proposer_baseline": float(self.proposer_baseline),
            "solver_updater_step": int(self.solver_updater._step),
            "proposer_updater_step": int(self.proposer_updater._step),
            "py_random_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            try:
                trainer_state["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        torch.save(trainer_state, os.path.join(tmp_dir, "trainer_state.pt"))

        # Write completion marker and atomically publish the folder
        with open(os.path.join(tmp_dir, "SAVE_OK"), "w") as f:
            f.write("ok\n")

        try:
            os.replace(tmp_dir, final_dir)   # atomic rename on same filesystem
        except Exception:
            # If rename failed, keep tmp dir and log
            print(f"[Checkpoint] WARNING: atomic rename failed; keeping {tmp_dir}")
            return

        print(f"[Checkpoint] Saved: {os.path.basename(final_dir)}")

        # Retain only last K (≥2) complete checkpoints for this run
        try:
            _retain_last_k_checkpoints(run_dir, k=self.cfg.max_checkpoints)
        except Exception as e:
            print(f"[Checkpoint] Retention skipped due to error: {e}")
    
    def update_baseline(self, which: str, reward: float):
        if which == "solver":
            self.solver_baseline = self.momentum * self.solver_baseline + (1 - self.momentum) * reward
        else:
            self.proposer_baseline = self.momentum * self.proposer_baseline + (1 - self.momentum) * reward

    def _wandb_log_step(
        self,
        step: int,
        image: Optional[Image.Image],
        maj_count: int,
        solver_rewards_raw: List[float],
        solver_rewards_soft: List[float],       # CHANGED: log soft rewards
        proposer_reward: float,                  # CHANGED: continuous proposer reward
        question: str,
        solver_answers_raw: List[str],
        maj_answer: str,
        proposer_out: str,
        solver_stats: Optional[Dict[str, float]],
        proposer_stats: Optional[Dict[str, float]],
        entropy_nats: float,
        maj_frac: float,
        pre_words_mean: float,
        ans_hist: Dict[str, int],
    ):
        if self.wandb_run is None:
            return
        metrics: Dict[str, object] = {
            "train/step": step,
            "train/maj_count": maj_count,
            "train/maj_frac": maj_frac,
            "train/num_solver_samples": self.cfg.num_solver_samples,
            "train/solver_reward_mean_raw": sum(solver_rewards_raw) / max(1, len(solver_rewards_raw)),
            "train/solver_reward_mean_soft": sum(solver_rewards_soft) / max(1, len(solver_rewards_soft)),
            "train/proposer_reward_gauss": proposer_reward,
            "train/solver_baseline": self.solver_baseline,
            "train/proposer_baseline": self.proposer_baseline,
            "train/entropy_nats": entropy_nats,
            "train/pre_words_mean": pre_words_mean,
            "text/question": question,
            "text/maj_answer": maj_answer,
            "text/solver_answers": ", ".join(solver_answers_raw),
            "text/proposer_out": proposer_out,
            "text/answer_hist": json.dumps(ans_hist, ensure_ascii=False),
        }
        if solver_stats:
            metrics.update({
                "solver/ce_loss_mean": solver_stats.get("ce_loss_mean"),
                "solver/kl_loss_mean": solver_stats.get("kl_loss_mean"),
                "solver/advantage_mean": solver_stats.get("advantage_mean"),
                "solver/kl_coef": solver_stats.get("kl_coef_after"),
            })
        if proposer_stats:
            metrics.update({
                "proposer/ce_loss": proposer_stats.get("ce_loss"),
                "proposer/kl_loss": proposer_stats.get("kl_loss"),
                "proposer/advantage": proposer_stats.get("advantage"),
                "proposer/kl_coef": proposer_stats.get("kl_coef_after"),
            })

        # NEW: clearer KL β labels and data path
        metrics["kl/solver_beta"] = (solver_stats.get("kl_coef_after") if solver_stats else self.solver_updater.kl_coef)
        metrics["kl/proposer_beta"] = (proposer_stats.get("kl_coef_after") if proposer_stats else self.proposer_updater.kl_coef)
        metrics["data/image_path"] = getattr(self, "_last_image_path", None)

        if self.cfg.wandb_log_images_every > 0 and (step % self.cfg.wandb_log_images_every) == 0 and image is not None:
            try: metrics["vis/image"] = wandb.Image(image, caption=f"Step {step}")
            except Exception: pass
        wandb.log(metrics, step=step)

    def maybe_empty_cache(self, step: int):
        # NEW: periodic cleanup (GPU + CPU) to mitigate fragmentation/OOM
        if torch.cuda.is_available() and self.cfg.clear_cache_every > 0 and (step % self.cfg.clear_cache_every) == 0:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try: torch.cuda.ipc_collect()
            except Exception: pass
            gc.collect()

    def train(self):
        cfg = self.cfg
        probe = None
        if cfg.learnability_probe:
            from experiments.methods.ours.learnability.heldout import HeldoutProbe
            probe = HeldoutProbe(cfg.learnability_probe, self.bank.items, self.run_dir, cfg.total_steps,
                                 cfg.max_new_tokens_solver, score_final_rollout)
            probe.preflight(self.solver, cfg.start_step)
        print(f"Starting training for {cfg.total_steps} steps.")
        for step in range(cfg.start_step + 1, cfg.total_steps + 1):
            # Deterministic data selection per-step
            if self.bank is not None:
                image, meta = self.bank.sample_by_iter(step)
            else:
                image, meta = self.pool.sample_by_iter(step)
            self._last_image_path = meta.get("path")

            # 1) PROPOSER question (bank mode: the fixed question; the proposer is neither run nor updated)
            proposer_prompt = build_proposer_prompt(meta)
            if self.bank is not None:
                proposer_out = ""
                question = meta["question"].replace("\n", " ").strip()
            else:
                proposal = self.proposer.core.rollouts(
                    self.proposer.adapter_name, image, proposer_prompt, 1,
                    max_new_tokens=cfg.max_new_tokens_proposer, temperature=cfg.temp, top_p=cfg.top_p
                )[0]
                proposer_out = proposal.text
                question = strip_tags(proposer_out, "question") or proposer_out.strip()
                question = question.replace("\n", " ").strip()
                if not question:
                    question = "What is the most prominent value shown in the image?"

            # 2) SOLVER answers N times
            solver_answers_raw, solver_answers_norm = [], []
            pre_words_list: List[int] = []
            solver_prompt = meta["question"] if cfg.solver_prompt == "bank" else build_solver_prompt(question, cfg.solver_prompt)
            def generate(n, prefix=""):
                return self.solver.core.rollouts(self.solver.adapter_name, image, solver_prompt, n,
                                                cfg.max_new_tokens_solver, cfg.temp, cfg.top_p, prefix)

            if cfg.solver_label in ("final", "agreement_final"):  # forced-reasoning samples first, then free ones; two batched calls
                rollouts = generate(cfg.forced_reason, cfg.reason_prefix) + generate(cfg.num_solver_samples - cfg.forced_reason)
            else:
                rollouts = [generate(1)[0] for _ in range(cfg.num_solver_samples)]
            solver_completions = [r.text for r in rollouts]
            for sol_out in solver_completions:
                ans = strip_tags(sol_out, "answer")
                if ans is None:
                    lines = [ln.strip() for ln in sol_out.strip().splitlines() if ln.strip()]
                    ans = lines[-1] if lines else "unknown"
                ans_norm = normalize_answer(ans)
                solver_answers_raw.append(ans)
                solver_answers_norm.append(ans_norm)
                pre_words_list.append(pre_answer_word_count(sol_out))

            maj_answer, maj_count = majority_vote(solver_answers_norm)
            maj_frac = maj_count / float(cfg.num_solver_samples)

            # Histogram + entropy
            hist: Dict[str, int] = {}
            for a in solver_answers_norm:
                hist[a] = hist.get(a, 0) + 1
            probs = [c / float(cfg.num_solver_samples) for c in hist.values()]
            entropy_nats = shannon_entropy_nats(probs)

            # --- 3) REWARDS (Set A #1) ---
            # Solver RAW (for logging only)
            solver_rewards_raw = [1.0 if a == maj_answer else 0.0 for a in solver_answers_norm]
            # Solver SOFT: p(answer)^gamma with length penalty
            target_w = max(1, cfg.len_penalty_target_words)
            penalties = [min(1.0, max(0.0, (pw - target_w) / float(target_w))) for pw in pre_words_list]
            # per-sample p(answer)
            prob_map = {ans: count / float(cfg.num_solver_samples) for ans, count in hist.items()}
            solver_probs_per_sample = [prob_map[a] for a in solver_answers_norm]
            gold_acc = [vqa_accuracy(a, meta["answers"]) for a in solver_answers_raw] if self.bank is not None else None
            # gold arm: the same shaping, with VQA accuracy against the human answers in place of p(answer)
            label_scores = gold_acc if cfg.solver_label == "gold" else solver_probs_per_sample
            solver_rewards_soft = [
                (p ** cfg.solver_soft_gamma) * (1.0 - cfg.len_penalty_weight * pen)
                for p, pen in zip(label_scores, penalties)
            ]
            final_checks = None
            agree_final_maj = None
            if cfg.solver_label in ("final", "agreement_final"):
                gen_len = [len(r.token_ids) for r in rollouts]
                cut = [not r.finished for r in rollouts]
                final_checks = [score_final_rollout(r, meta["answer_type"], meta["answers"][0],
                                                    phrase_max_words=cfg.phrase_max_words) for r in rollouts]
                if cfg.solver_label == "final":
                    solver_rewards_soft = [ok - cfg.reason_cost * float(rs) for ok, rs in final_checks]
                else:
                    # Matched majority-vote agreement control: exact same final-answer extractor, EOS check,
                    # phrase guard and Dr. GRPO update, replacing verified gold target with Solver majority vote.
                    extracted = [extract_final_value(r.text, meta["answer_type"]) if r.finished else "" for r in rollouts]
                    non_empty = [v for v in extracted if v]
                    if non_empty:
                        agree_final_maj, _ = majority_vote(non_empty)
                    solver_rewards_soft = []
                    for r, val, (_, rs) in zip(rollouts, extracted, final_checks):
                        ok = bool(agree_final_maj and r.finished and val == agree_final_maj)
                        if ok and meta["answer_type"] == "text" and cfg.phrase_max_words > 0 and len(r.text.split()) > cfg.phrase_max_words:
                            ok = False
                        solver_rewards_soft.append(float(ok) - cfg.reason_cost * float(rs))
            # Proposer: Gaussian on entropy
            proposer_reward = gaussian_reward(entropy_nats, cfg.prop_entropy_mu, cfg.prop_entropy_sigma)

            # 4) Update solver (use SOFT reward!)
            solver_stats_list = []
            group_mean = sum(solver_rewards_soft) / len(solver_rewards_soft)
            decision_y = None
            if cfg.decision_bce and final_checks is not None:
                rs_r = [r for k, (r, (_, rs)) in enumerate(zip(solver_rewards_soft, final_checks)) if k < cfg.forced_reason or rs]
                rs_d = [r for k, (r, (_, rs)) in enumerate(zip(solver_rewards_soft, final_checks)) if k >= cfg.forced_reason and not rs]
                if rs_r and rs_d:
                    decision_y = 1.0 if sum(rs_r) / len(rs_r) > sum(rs_d) / len(rs_d) else 0.0
            zero_var = (cfg.skip_zero_var and cfg.solver_label in ("final", "agreement_final")
                        and max(solver_rewards_soft) - min(solver_rewards_soft) < 1e-9)
            zero_var_skip = zero_var and not self.solver_updater.uses_kl and decision_y is None
            for k, (rollout, r_soft) in enumerate(zip(rollouts, solver_rewards_soft)):
                if zero_var_skip:
                    break
                baseline = group_mean if cfg.solver_label in ("final", "agreement_final") else self.solver_baseline
                stats = self.solver_updater.step(
                    image=image, prompt=solver_prompt, completion=rollout,
                    reward=r_soft, baseline=r_soft if zero_var else baseline,
                    decision_target=(decision_y if k == 0 else None),
                    group_pos=(k, len(rollouts))
                )
                solver_stats_list.append(stats)
                self.update_baseline("solver", r_soft)

            solver_stats = None
            if solver_stats_list:
                ce_mean = sum(s["ce_loss"] for s in solver_stats_list) / len(solver_stats_list)
                kl_mean = sum(s["kl_loss"] for s in solver_stats_list) / len(solver_stats_list)
                adv_mean = sum(s["advantage"] for s in solver_stats_list) / len(solver_stats_list)
                solver_stats = {
                    "ce_loss_mean": ce_mean,
                    "kl_loss_mean": kl_mean,
                    "advantage_mean": adv_mean,
                    "kl_coef_after": solver_stats_list[-1]["kl_coef_after"],
                    "grad_norms": [s["grad_norm"] for s in solver_stats_list],
                }

            # 5) Update proposer (every k steps) — reward is continuous now
            proposer_stats = None
            if (step % cfg.proposer_update_freq) == 0 and not cfg.freeze_proposer and self.bank is None:
                proposer_stats = self.proposer_updater.step(
                    image=image, prompt=proposer_prompt, completion=proposal,
                    reward=proposer_reward, baseline=self.proposer_baseline
                )
                self.update_baseline("proposer", proposer_reward)

            # 6) Logging
            pre_words_mean = sum(pre_words_list) / max(1, len(pre_words_list))
            print(f"[Step {step:03d}] maj={maj_count}/{cfg.num_solver_samples} "
                  f"maj_frac={maj_frac:.2f} H={entropy_nats:.3f} "
                  f"proposer_r_gauss={proposer_reward:.2f} "
                  f"solver_r_raw={sum(solver_rewards_raw)/len(solver_rewards_raw):.2f} "
                  f"solver_r_soft={sum(solver_rewards_soft)/len(solver_rewards_soft):.2f} "
                  f"pre_words={pre_words_mean:.1f}")
            print(f"Q: {question}")
            print(f"A: [{', '.join(solver_answers_raw)}]  | MAJ: {maj_answer}")

            self._wandb_log_step(
                step=step, image=image, maj_count=maj_count,
                solver_rewards_raw=solver_rewards_raw,
                solver_rewards_soft=solver_rewards_soft,
                proposer_reward=proposer_reward,
                question=question,
                solver_answers_raw=solver_answers_raw,
                maj_answer=maj_answer,
                proposer_out=proposer_out,
                solver_stats=solver_stats,
                proposer_stats=proposer_stats,
                entropy_nats=entropy_nats,
                maj_frac=maj_frac,
                pre_words_mean=pre_words_mean,
                ans_hist=hist,
            )

            # NEW: Append per-iteration JSONL log
            self._append_iter_log({
                "step": step,
                "image_path": meta.get("path"),
                "proposer_question": question,
                "proposer_out_xml": proposer_out,
                "solver_answers_raw": solver_answers_raw,
                "solver_answers_norm": solver_answers_norm,
                "solver_rewards_raw": solver_rewards_raw,
                "solver_rewards_soft": solver_rewards_soft,
                "maj_answer": maj_answer,
                "maj_count": maj_count,
                "maj_frac": maj_frac,
                "entropy_nats": entropy_nats,
                "proposer_reward_gauss": proposer_reward,
                "pre_answer_word_counts": pre_words_list,
                "answer_hist": hist,
                **({"qid": meta.get("qid"), "gold_answers": meta["answers"], "gold_acc": gold_acc,
                    "solver_label": cfg.solver_label} if self.bank is not None else {}),
                **({"proposer_frozen": True} if cfg.freeze_proposer else {}),
                **({"kind": meta.get("kind"), "answer_type": meta.get("answer_type"),
                    "forced": [k < cfg.forced_reason for k in range(cfg.num_solver_samples)],
                    "correct": [c for c, _ in final_checks], "reasoned": [r for _, r in final_checks],
                    "gen_tokens": gen_len, "cut": cut, "lp_first": [st["lp_first"] for st in solver_stats_list],
                    "decision_y": decision_y, "zero_var": zero_var, "zero_var_skip": zero_var_skip,
                    "solver_completions": solver_completions}
                   if final_checks is not None else {}),
                # 21 Nov 2026: solver KL to the reference and beta (wandb only before; needed to check --fix_kl_ref)
                **({"solver_kl_mean": solver_stats["kl_loss_mean"], "solver_kl_coef": solver_stats["kl_coef_after"],
                    "solver_grad_norms": solver_stats["grad_norms"]}
                   if solver_stats else {}),
            })

            # 7) Periodic memory cleanup (GPU + CPU)
            self.maybe_empty_cache(step)

            # 8) Save weights (adapters if LoRA) + trainer state periodically
            if self.cfg.save_every and (step % self.cfg.save_every) == 0:
                self._save_checkpoint(step)
            if self.cfg.stop_after_s and step < cfg.total_steps and time.time() - _PROC_T0 > self.cfg.stop_after_s:
                if not (self.cfg.save_every and (step % self.cfg.save_every) == 0):
                    self._save_checkpoint(step)
                print(f"[StopAfter] {time.time() - _PROC_T0:.0f} s > {self.cfg.stop_after_s:.0f} s: checkpoint at step {step} saved; exiting for resume", flush=True)
                break
            if probe is not None and step == cfg.total_steps and not (cfg.save_every and step % cfg.save_every == 0):
                self._save_checkpoint(step)

        else:
            if probe is not None:
                probe.finish(self.solver)

        if self.wandb_run is not None:
            try: wandb.finish()
            except Exception: pass


# ----------------------------
# CLI
# ----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("SQLM VLM (self-evolving) — Set A #1 continuous rewards")

    # Data
    p.add_argument("--data_dir", type=str, default=os.environ.get("DATA_DIR", "images/train"),
                   help="Folder (recursive) containing all training images.")
    p.add_argument(
        "--include_subfolders",
        type=str,
        default=os.environ.get("INCLUDE_SUBFOLDERS", None),
        help="Comma-separated list of FIRST-LEVEL subfolder names under --data_dir to include. "
             "Default: load ALL subfolders."
    )

    # Models
    p.add_argument("--solver_model", type=str, default=os.environ.get("SOLVER_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"))
    p.add_argument("--proposer_model", type=str, default=os.environ.get("PROPOSER_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"))

    # Device / precision
    p.add_argument("--device", type=str, default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--dtype", type=str, default=os.environ.get("DTYPE", "bfloat16"), choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device_map", type=str, default=os.environ.get("DEVICE_MAP", "auto"),
                   help="HF device map (e.g., auto, balanced, sequential, cpu)")

    # Training
    p.add_argument("--total_steps", type=int, default=int(os.environ.get("TOTAL_STEPS", "100")))
    p.add_argument("--proposer_update_freq", type=int, default=int(os.environ.get("PROP_FREQ", "5")))
    p.add_argument("--num_solver_samples", type=int, default=int(os.environ.get("N_SAMPLES", "5")))
    p.add_argument("--lr", type=float, default=float(os.environ.get("LR", "1e-6")))
    p.add_argument("--weight_decay", type=float, default=float(os.environ.get("WEIGHT_DECAY", "0.01")))
    p.add_argument("--grad_clip", type=float, default=float(os.environ.get("GRAD_CLIP", "1.0")))
    p.add_argument("--temp", type=float, default=float(os.environ.get("TEMP", "1.0")))
    p.add_argument("--top_p", type=float, default=float(os.environ.get("TOP_P", "1.0")))
    p.add_argument("--max_new_tokens_solver", type=int, default=int(os.environ.get("MAX_NEW_TOKENS_SOLVER", "128")))
    p.add_argument("--max_new_tokens_proposer", type=int, default=int(os.environ.get("MAX_NEW_TOKENS_PROPOSER", "128")))
    p.add_argument("--freeze_vision", action="store_true", default=(os.environ.get("FREEZE_VISION", "1") != "0"))
    p.add_argument("--no-freeze-vision", dest="freeze_vision", action="store_false")

    # Reward shaping
    p.add_argument("--len_penalty_weight", type=float, default=float(os.environ.get("LEN_PENALTY_WEIGHT", "0.10")))
    p.add_argument("--len_penalty_target_words", type=int, default=int(os.environ.get("LEN_PENALTY_TARGET_WORDS", "6")))
    p.add_argument("--solver_soft_gamma", type=float, default=float(os.environ.get("SOLVER_SOFT_GAMMA", "0.7")))
    p.add_argument("--prop_entropy_mu", type=float, default=float(os.environ.get("PROP_ENTROPY_MU", "0.90")))
    p.add_argument("--prop_entropy_sigma", type=float, default=float(os.environ.get("PROP_ENTROPY_SIGMA", "0.35")))

    # Adaptive KL
    p.add_argument("--kl_target", type=float, default=float(os.environ.get("KL_TARGET", "0.02")))
    p.add_argument("--kl_adapt_rate", type=float, default=float(os.environ.get("KL_ADAPT_RATE", "0.10")))
    p.add_argument("--kl_coef", type=float, default=float(os.environ.get("KL_COEF", "1e-3")))

    # Repro
    p.add_argument("--freeze_proposer", action="store_true")
    p.add_argument("--question_bank", type=str, default=None)
    p.add_argument("--learnability_probe", help="JSON specification for a step-0 and final held-out learnability check")
    p.add_argument("--solver_label", type=str, default="agreement", choices=["agreement", "gold", "final", "agreement_final"])
    p.add_argument("--solver_prompt", type=str, default="evolmm", choices=["evolmm", "direct", "bank"])
    p.add_argument("--forced_reason", type=int, default=0)
    p.add_argument("--reason_cost", type=float, default=0.0)
    p.add_argument("--loss_norm", choices=["mean", "sum"], default="mean")
    p.add_argument("--loss_norm_const", type=float, default=64.0)
    p.add_argument("--stop_after_s", type=float, default=0.0)
    p.add_argument("--resume_latest", action="store_true")
    p.add_argument("--group_update", action="store_true")
    p.add_argument("--skip_zero_var", action="store_true")
    p.add_argument("--phrase_max_words", type=int, default=0)
    p.add_argument("--reason_prefix", type=str, default=REASON_PREFIX, help="spaces may be written as + (spec files are word-split)")
    p.add_argument("--decision_weight", type=float, default=0.0)
    p.add_argument("--decision_bce", type=float, default=0.0)
    p.add_argument("--keep_all_checkpoints", action="store_true")
    p.add_argument("--fix_proposer_grad", action="store_true")
    p.add_argument("--fix_kl_ref", action="store_true")
    p.add_argument("--fresh_only", action="store_true")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    p.add_argument("--output_dir", type=str, default=os.environ.get("OUTPUT_DIR", "runs"))
    p.add_argument("--save_every", type=int, default=int(os.environ.get("SAVE_EVERY", "50")))
    p.add_argument("--max_checkpoints", type=int, default=int(os.environ.get("MAX_CKPTS", "2")),
                help="Keep only the latest K checkpoints per run (min=2).")

    # LoRA
    p.add_argument("--use_lora_solver", action="store_true", default=(os.environ.get("USE_LORA_SOLVER", "0") == "1"))
    p.add_argument("--use_lora_proposer", action="store_true", default=(os.environ.get("USE_LORA_PROPOSER", "0") == "1"))
    p.add_argument("--lora_r", type=int, default=int(os.environ.get("LORA_R", "16")))
    p.add_argument("--lora_alpha", type=int, default=int(os.environ.get("LORA_ALPHA", "32")))
    p.add_argument("--lora_dropout", type=float, default=float(os.environ.get("LORA_DROPOUT", "0.05")))
    p.add_argument("--lora_targets", type=str,
                   default=os.environ.get("LORA_TARGETS", ",".join(DEFAULT_LORA_TARGETS)),
                   help="Comma-separated target module names for LoRA (include 'mm_projector' for vision-language)")

    # W&B
    p.add_argument("--wandb_mode", type=str, default=os.environ.get("WANDB_MODE", "disabled"),
                   choices=["online", "offline", "disabled"])
    p.add_argument("--wandb_project", type=str, default=os.environ.get("WANDB_PROJECT", "sqlm"))
    p.add_argument("--wandb_entity", type=str, default=os.environ.get("WANDB_ENTITY", None))
    p.add_argument("--wandb_run_name", type=str, default=os.environ.get("WANDB_RUN_NAME", None))
    p.add_argument("--wandb_log_images_every", type=int, default=int(os.environ.get("WANDB_LOG_IMAGES_EVERY", "0")))

    # OOM guard
    p.add_argument("--clear_cache_every", type=int, default=int(os.environ.get("CLEAR_CACHE_EVERY", "25")),
                   help="Every N outer steps, call CUDA empty_cache/ipc_collect and gc.collect")

    return p.parse_args()


def build_config_from_args(args: argparse.Namespace) -> Config:
    lora_targets = tuple([s.strip() for s in (args.lora_targets or "").split(",") if s.strip()]) or DEFAULT_LORA_TARGETS
    include_subfolders = None
    if args.include_subfolders:
        parsed = [s.strip() for s in args.include_subfolders.split(",") if s.strip()]
        include_subfolders = tuple(parsed) if parsed else None
    cfg = Config(
        solver_model_name=args.solver_model,
        proposer_model_name=args.proposer_model,
        device=args.device, dtype=args.dtype, device_map=args.device_map,
        total_steps=args.total_steps, proposer_update_freq=args.proposer_update_freq,
        num_solver_samples=args.num_solver_samples, lr=args.lr, weight_decay=args.weight_decay,
        grad_clip=args.grad_clip, temp=args.temp, top_p=args.top_p,
        max_new_tokens_solver=args.max_new_tokens_solver, max_new_tokens_proposer=args.max_new_tokens_proposer,
        data_dir=args.data_dir, freeze_vision=args.freeze_vision, seed=args.seed,
        use_lora_solver=args.use_lora_solver, use_lora_proposer=args.use_lora_proposer,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        lora_target_modules=lora_targets, wandb_mode=args.wandb_mode, wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity, wandb_run_name=args.wandb_run_name, wandb_log_images_every=args.wandb_log_images_every,
        len_penalty_weight=args.len_penalty_weight, len_penalty_target_words=args.len_penalty_target_words,
        solver_soft_gamma=args.solver_soft_gamma, prop_entropy_mu=args.prop_entropy_mu, prop_entropy_sigma=args.prop_entropy_sigma,
        kl_target=args.kl_target, kl_adapt_rate=args.kl_adapt_rate, kl_coef=args.kl_coef,
        clear_cache_every=args.clear_cache_every,
        output_dir=args.output_dir,
        save_every=args.save_every,
        max_checkpoints=max(2, int(args.max_checkpoints)),
        include_subfolders=include_subfolders,
        freeze_proposer=args.freeze_proposer, question_bank=args.question_bank,
        learnability_probe=args.learnability_probe,
        solver_label=args.solver_label, solver_prompt=args.solver_prompt, keep_all_checkpoints=args.keep_all_checkpoints,
        fix_proposer_grad=args.fix_proposer_grad, fix_kl_ref=args.fix_kl_ref, fresh_only=args.fresh_only,
        forced_reason=args.forced_reason, reason_cost=args.reason_cost, loss_norm=args.loss_norm, loss_norm_const=args.loss_norm_const, stop_after_s=args.stop_after_s, resume_latest=args.resume_latest, group_update=args.group_update, skip_zero_var=args.skip_zero_var, phrase_max_words=args.phrase_max_words, reason_prefix=args.reason_prefix.replace('+', ' '), decision_weight=args.decision_weight,
        decision_bce=args.decision_bce,
    )
    return cfg

def _read_meta_is_lora(dir_path: str) -> bool | None:
    meta_path = os.path.join(dir_path, "checkpoint_meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return bool(meta.get("is_lora"))
    except Exception:
        return None

def _prune_other_checkpoints(run_dir: str, keep_step: int):
    """Delete all step_* except the chosen one."""
    keep_name = f"step_{keep_step:05d}"
    for d in os.listdir(run_dir):
        if d.startswith("step_") and d != keep_name:
            shutil.rmtree(os.path.join(run_dir, d), ignore_errors=True)

def maybe_autoresume(cfg):
    run_name = cfg.wandb_run_name
    if not run_name:
        return cfg

    run_dir = os.path.join(cfg.output_dir, run_name)
    step, step_dir = (_list_valid_ckpts(run_dir) or [(None, None)])[-1]
    if step is None:
        return cfg
    if getattr(cfg, "fresh_only", False):
        raise SystemExit(f"[fresh_only] {run_dir} already has checkpoints")

    solver_dir = os.path.join(step_dir, "solver")
    meta = pathlib.Path(solver_dir) / "checkpoint_meta.json"
    if not meta.is_file() or json.loads(meta.read_text()).get("replay_schema") != REPLAY_SCHEMA:
        raise SystemExit(f"[Auto-Resume] {step_dir} uses a different training replay. Start a fresh run.")
    proposer_dir = os.path.join(step_dir, "proposer")
    if not os.path.isdir(proposer_dir):
        proposer_dir = solver_dir  # shared backbone case

    is_lora = _read_meta_is_lora(solver_dir)
    print(f"[Auto-Resume] Using checkpoint: {step_dir} (is_lora={is_lora})")
    cfg.start_step = int(step)

    if is_lora is True:
        if not getattr(cfg, "use_lora_solver", False):
            print("[Auto-Resume] Forcing --use_lora_solver to match checkpoint.")
            cfg.use_lora_solver = True
        if not getattr(cfg, "use_lora_proposer", False):
            print("[Auto-Resume] Forcing --use_lora_proposer to match checkpoint.")
            cfg.use_lora_proposer = True
        cfg.load_solver_adapter = solver_dir
        cfg.load_proposer_adapter = proposer_dir
    elif is_lora is False:
        cfg.solver_model_name = solver_dir
        cfg.proposer_model_name = proposer_dir
        cfg.use_lora_solver = False
        cfg.use_lora_proposer = False
        cfg.load_solver_adapter = None
        cfg.load_proposer_adapter = None
    else:
        print("[Auto-Resume] Unknown LoRA/full; leaving cfg flags as-is.")

    if getattr(cfg, "keep_all_checkpoints", False):
        # keep every complete checkpoint; delete only incomplete or newer-than-resume dirs (they would be rewritten)
        for d in os.listdir(run_dir):
            full = os.path.join(run_dir, d); n = _parse_step_num(d)
            if n >= 0 and (n > cfg.start_step or not _is_complete_ckpt(full)):
                shutil.rmtree(full, ignore_errors=True); print(f"[Auto-Resume] removed {d} (incomplete or after resume)")
        cfg._resume_dir = step_dir  # 26 Nov 2026 fix: the released code returned here without it (state never restored)
        return cfg
    try:
        _prune_other_checkpoints(run_dir, keep_step=cfg.start_step)
        print(f"[Auto-Resume] Pruned others; kept step_{cfg.start_step:05d}")
    except Exception as e:
        print(f"[Auto-Resume] Prune skipped: {e}")

    # NEW: carry the step_dir for the trainer to load optimizer/RNG state
    cfg._resume_dir = step_dir

    return cfg

def _parse_step_num(name: str) -> int:
    m = re.match(r"^step_(\d+)$", name)
    return int(m.group(1)) if m else -1

def _is_complete_ckpt(step_dir: str) -> bool:
    """A 'complete' checkpoint has SAVE_OK and a solver/ subdir with metadata or weights."""
    if not os.path.isdir(step_dir):
        return False
    if not os.path.isfile(os.path.join(step_dir, "SAVE_OK")):
        return False
    solver_dir = os.path.join(step_dir, "solver")
    if not os.path.isdir(solver_dir):
        return False
    # meta or weight presence
    has_meta = os.path.isfile(os.path.join(solver_dir, "checkpoint_meta.json"))
    has_any_weight = any(os.path.isfile(os.path.join(solver_dir, f))
                         for f in ("adapter_config.json", "adapter_model.bin",
                                   "adapter_model.safetensors",
                                   "pytorch_model.bin", "model.safetensors",
                                   "config.json"))
    return has_meta or has_any_weight

def _list_valid_ckpts(run_dir: str) -> list[tuple[int, str]]:
    """Return sorted [(step, path), ...] of complete step_* directories."""
    if not os.path.isdir(run_dir):
        return []
    pairs = []
    for d in os.listdir(run_dir):
        step = _parse_step_num(d)
        if step >= 0:
            full = os.path.join(run_dir, d)
            if _is_complete_ckpt(full):
                pairs.append((step, full))
    return sorted(pairs, key=lambda x: x[0])

def _retain_last_k_checkpoints(run_dir: str, k: int = 2):
    """Keep only the last k complete checkpoints; delete older ones."""
    k = max(2, int(k))
    ckpts = _list_valid_ckpts(run_dir)
    if len(ckpts) <= k:
        return
    to_delete = ckpts[:-k]  # all but the last k
    for step, path in to_delete:
        try:
            shutil.rmtree(path, ignore_errors=True)
            print(f"[Checkpoint] Pruned: {os.path.basename(path)}")
        except Exception as e:
            print(f"[Checkpoint] Prune failed for {path}: {e}")

# ----------------------------
# Entrypoint
# ----------------------------
def main():
    args = parse_args()
    cfg = build_config_from_args(args)
    cfg = maybe_autoresume(cfg)
    print(cfg); print("=" * 50)
    trainer = SQLM_VLM_Trainer(cfg)
    trainer.train()

if __name__ == "__main__":
    main()
