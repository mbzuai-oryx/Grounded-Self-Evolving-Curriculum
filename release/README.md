# Grounded Learning Curriculum — Gate-Verified Adapter Release

Every checkpoint in `release/adapters/` is a standard HuggingFace `peft` LoRA Solver adapter accompanied by:
- `adapter_config.json`: PEFT configuration pointing to the canonical HuggingFace Hub base model ID and exact commit revision.
- `adapter_model.safetensors`: Solver LoRA weights (verified SHA-256 in [`MANIFEST.json`](MANIFEST.json)).
- `learnability_receipt.json`: Pre-registered pixel-disjoint `HeldoutProbe` verification receipt (`passed: true`, greedy accuracy gain, cutoff delta, and probe SHA-256 pins).

## Scientific Integrity & Release Policy
1. **Mandatory Pre-Registered Learnability Gate:** No evidence run that failed its own `HeldoutProbe` gate is included here or reported in our paper tables.
2. **Zero Inference Overhead / Zero External Tools at Test Time:** Frozen detectors (`RT-DETRv2`, `OWLv2`) and `DePlot` are used strictly during training target construction on unlabeled images (and are completely absent in the `zero_tool` adapters). At inference time, only the base VLM + Solver LoRA adapter runs.
3. **Evaluation Boundary:** Zero benchmark images or reference answers are included in this release or used in training/probe selection.

Inspect all released adapters, scores, and SHA-256 checksums with:

```bash
python3 -m glc list-adapters
```
