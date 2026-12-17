"""Unit tests for the modular `glc` public package (consolidation, answer extraction, CLI)."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from glc import GroundedVLM, __version__, block_diagonal_lora_tensors, consolidate_peft_adapters, extract_final_segment  # noqa: E402


class TestGLCPackage(unittest.TestCase):
    def test_version_and_exports(self):
        self.assertTrue(__version__)
        self.assertTrue(callable(GroundedVLM))

    def test_extract_final_segment(self):
        self.assertEqual(extract_final_segment(r"Step 1... \boxed{42}"), "42")
        self.assertEqual(extract_final_segment("Looking at the bars, A=10, B=15.\nAnswer: B"), "B")
        self.assertEqual(extract_final_segment("First line\nyes"), "yes")
        self.assertEqual(extract_final_segment(""), "")

    def test_block_diagonal_consolidation_roundtrip(self):
        from safetensors.torch import save_file

        gen = torch.Generator().manual_seed(123)
        t1 = {
            "layer.0.self_attn.q_proj.lora_A.weight": torch.randn(16, 32, generator=gen),
            "layer.0.self_attn.q_proj.lora_B.weight": torch.randn(24, 16, generator=gen),
        }
        t2 = {
            "layer.0.self_attn.q_proj.lora_A.weight": torch.randn(32, 32, generator=gen),
            "layer.0.self_attn.q_proj.lora_B.weight": torch.randn(24, 32, generator=gen),
            "layer.0.linear_attn.in_proj_qkv.lora_A.weight": torch.randn(32, 20, generator=gen),
            "layer.0.linear_attn.in_proj_qkv.lora_B.weight": torch.randn(28, 32, generator=gen),
        }
        with TemporaryDirectory() as tmp:
            d1, d2, dout = Path(tmp) / "s1", Path(tmp) / "s2", Path(tmp) / "out"
            d1.mkdir()
            d2.mkdir()
            (d1 / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "peft_type": "LORA"}))
            (d2 / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64, "peft_type": "LORA"}))
            save_file(t1, str(d1 / "adapter_model.safetensors"))
            save_file(t2, str(d2 / "adapter_model.safetensors"))

            consolidate_peft_adapters(d1, d2, dout, w_stage1=0.50, w_stage2=0.55, w_stage2_exclusive=0.85)
            cfg_out = json.loads((dout / "adapter_config.json").read_text())
            self.assertEqual(cfg_out["r"], 48)
            self.assertEqual(cfg_out["lora_alpha"], 96)

            comb = block_diagonal_lora_tensors(t1, t2, 16, 32, 0.50, 0.55, 0.85)
            dw_shared = 2.0 * (
                comb["layer.0.self_attn.q_proj.lora_B.weight"] @ comb["layer.0.self_attn.q_proj.lora_A.weight"]
            )
            ref_shared = 0.50 * 2.0 * (
                t1["layer.0.self_attn.q_proj.lora_B.weight"] @ t1["layer.0.self_attn.q_proj.lora_A.weight"]
            ) + 0.55 * 2.0 * (
                t2["layer.0.self_attn.q_proj.lora_B.weight"] @ t2["layer.0.self_attn.q_proj.lora_A.weight"]
            )
            torch.testing.assert_close(dw_shared, ref_shared, atol=1e-5, rtol=1e-5)

    def test_cli_list_adapters_and_help(self):
        res_help = subprocess.run([sys.executable, "-m", "glc", "--help"], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(res_help.returncode, 0)
        self.assertIn("consolidate", res_help.stdout)
        res_list = subprocess.run(
            [sys.executable, "-m", "glc", "list-adapters"], cwd=str(ROOT), capture_output=True, text=True
        )
        self.assertEqual(res_list.returncode, 0)
        self.assertIn("qwen35_9b_grounded_bank_s42", res_list.stdout)


if __name__ == "__main__":
    unittest.main()
