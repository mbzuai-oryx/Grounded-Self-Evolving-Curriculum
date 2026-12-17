"""Standalone HuggingFace + PEFT Inference Wrapper for Grounded Learning Curriculum Models.

Zero cluster-specific paths: works out-of-the-box with HuggingFace Hub IDs (`Qwen/Qwen3.5-9B`,
`Qwen/Qwen3-VL-8B-Instruct`) or local checkpoints, plus any released PEFT adapter in `release/adapters/`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from PIL import Image

MAX_PIXELS_DEFAULT = 1_048_576
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_ANSWER_MARKER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer)\s*[:\-]\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


def extract_final_segment(text: str) -> str:
    """Extract the committed final-answer segment following our evaluation protocol (Appendix E.3).

    Returns the text inside the last \\boxed{...} or after the last 'Answer:' marker if present;
    otherwise returns the last non-empty line of the response.
    """
    s = (text or "").strip()
    if not s:
        return ""
    boxed = list(_BOXED_RE.finditer(s))
    markers = list(_ANSWER_MARKER_RE.finditer(s))
    last_box_pos = boxed[-1].start() if boxed else -1
    last_mk_pos = markers[-1].start() if markers else -1
    if last_box_pos >= 0 and last_box_pos >= last_mk_pos:
        return boxed[-1].group(1).strip()
    if last_mk_pos >= 0:
        seg = markers[-1].group(1).strip()
        return seg.splitlines()[0].strip() if seg else ""
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1] if lines else s


@dataclass
class Prediction:
    raw_text: str
    final_answer: str
    finished: bool
    num_tokens: int


class GroundedVLM:
    """Clean inference wrapper for Qwen3.5-9B / Qwen3-VL-8B + Grounded Learning Curriculum PEFT adapters."""

    def __init__(
        self,
        base_model: str | Path = "Qwen/Qwen3.5-9B",
        adapter_path: Optional[Union[str, Path]] = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_pixels: int = MAX_PIXELS_DEFAULT,
        local_files_only: bool = False,
    ) -> None:
        import torch
        import transformers
        import transformers.processing_utils as pu

        self.base_model = str(base_model)
        self.adapter_path = str(adapter_path) if adapter_path is not None else None
        self.device = device
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        cfg = transformers.AutoConfig.from_pretrained(self.base_model, local_files_only=local_files_only)
        cls = getattr(transformers, cfg.architectures[0])
        self.model = cls.from_pretrained(
            self.base_model,
            local_files_only=local_files_only,
            torch_dtype=torch_dtype,
            device_map={"": device},
        ).eval()

        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_path).eval()
            lora_b = [p for n, p in self.model.named_parameters() if ".lora_B." in n]
            if not (lora_b and any(bool(p.detach().abs().max() > 0) for p in lora_b)):
                raise RuntimeError(f"PEFT adapter weights failed to load or are all zero: {self.adapter_path}")

        mapping = getattr(pu, "MODALITY_TO_BASE_CLASS_MAPPING", {})
        old_tok = mapping.get("tokenizer")
        if old_tok == ("PreTrainedTokenizerBase", "MistralCommonBackend"):
            mapping["tokenizer"] = ("PreTrainedTokenizerBase", None)
        try:
            self.processor = transformers.AutoProcessor.from_pretrained(
                self.base_model, local_files_only=local_files_only
            )
        finally:
            if old_tok is not None:
                mapping["tokenizer"] = old_tok

        self.model_type = getattr(cfg, "model_type", "")
        if self.model_type.startswith("qwen") and hasattr(self.processor, "image_processor"):
            ip_size = dict(self.processor.image_processor.size)
            ip_size["longest_edge"] = max_pixels
            self.processor.image_processor.size = type(self.processor.image_processor.size)(**ip_size)

        tok = self.processor.tokenizer
        self.stop_ids = sorted(
            sid for sid in {
                tok.convert_tokens_to_ids("<|im_end|>"),
                tok.convert_tokens_to_ids("<|endoftext|>"),
                tok.eos_token_id,
            }
            if isinstance(sid, int) and sid >= 0
        )

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        question: str,
        max_new_tokens: int = 512,
        rerun_cutoff_tokens: int = 16384,
    ) -> Prediction:
        """Run greedy inference with thinking disabled and optional 16k continuation if cut off."""
        import torch

        pil_img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": question},
                ],
            }
        ]
        tpl_kwargs = {"enable_thinking": False} if self.model_type == "qwen3_5" else {}
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **tpl_kwargs
        )
        inputs = self.processor(text=[chat_text], images=[pil_img], return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        def _generate(cap: int) -> tuple[str, bool, int]:
            with torch.inference_mode():
                seq = self.model.generate(
                    **inputs,
                    max_new_tokens=cap,
                    do_sample=False,
                    eos_token_id=self.stop_ids,
                    pad_token_id=self.processor.tokenizer.pad_token_id or self.stop_ids[0],
                )
            gen_ids = seq[0, prompt_len:].tolist()
            finished = bool(gen_ids and gen_ids[-1] in self.stop_ids)
            if finished:
                gen_ids = gen_ids[:-1]
            decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return decoded, finished, len(gen_ids)

        text, finished, n_tok = _generate(max_new_tokens)
        if not finished and rerun_cutoff_tokens > max_new_tokens:
            text, finished, n_tok = _generate(rerun_cutoff_tokens)
        return Prediction(
            raw_text=text,
            final_answer=extract_final_segment(text),
            finished=finished,
            num_tokens=n_tok,
        )
