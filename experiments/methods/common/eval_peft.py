#!/usr/bin/env python3
"""Evaluate any method's checkpoint on our eleven benchmarks with our exact requests and prompts.

Same requests, image files, prompt assembly (src.standard_benchmarks.content_spec), pixel ceiling
(1,048,576), greedy decoding, per-benchmark token caps and stop tokens as our own panels. The model is
a base Qwen-VL directory plus, optionally, a PEFT LoRA adapter (EvoLMM, VISE, CVPD save these).
Other model families (12 Nov 2026: InternVL3.5-HF, LLaVA-OneVision-HF, Gemma3): same requests, prompts, greedy
decoding and caps; the image processor stays at the model's own native setting (the Qwen pixel ceiling does not
apply; InternVL tiling is switched on as in InternVL's own inference), stop tokens are the model's own end-of-turn/eos tokens, and float inputs are cast to bfloat16. Qwen models
take exactly the original code path. Settings are written to <out>/<endpoint>/model_info.json.
Output records match runs/quick_bench_20260924_001 so the existing scorers apply unchanged.
Resumes: requests already in any shard file of this endpoint are skipped.

  python3 eval_peft.py --base PATH [--adapter DIR] --endpoint NAME --out DIR --shard I --shards N [--suites a,b]

Reasoning sensitivity (12 Nov 2026, opt-in; the default path is unchanged): --reasoning replaces the last line of each
question (its answer-format instruction) by REASONING_LINE, --max_new_tokens overrides every cap, and an optional
--system_prompt_file adds a system message (InternVL3.5's official Thinking-mode prompt). Scored by score_reasoning.py
from the text after the last "Answer:".

Longer answer limits (16 Nov 2026, opt-in): --redo_cutoff DIR keeps only the requests whose answer in DIR/shard_*.jsonl
was cut off at the cap (finished = false); with --max_new_tokens N they are generated again, unchanged otherwise.
Decoding is greedy and one request at a time, so a finished answer cannot change with a larger cap and the new answer
should start with the old cut-off text (checked when scoring); finished answers are kept from DIR.

Custom request files (21 Nov 2026, opt-in; the default path is unchanged): --requests FILE replaces the benchmark
requests by FILE's rows (same schema; images[].image_relpath may be absolute), every row capped at --cap tokens. Used by
the harm probe (experiments/methods/ours/hard_questions/harm_probe.py), which holds no benchmark item.

Answer confidence (26 Nov 2026, opt-in; the default path is unchanged): --confidence DIR reads, for every request, the
answer stored in DIR/shard_*.jsonl (last record per request; the model's own greedy direct answer) and, instead of
generating, runs one forward pass over prompt + that answer (re-tokenized; at most CONF_TOKENS answer tokens). Each
record holds label-free confidence signals: p_top1 and entropy of the first answer position, p_first (probability of
the stored answer's first token), mean_lp / min_p over the scored answer tokens, plus n_scored, n_answer and
finished_orig. Used by experiments/methods/ours/reasoning_lever/confidence_routing.py; no answer key is read.

Batched generation (26 Nov 2026, opt-in; the default path is unchanged): --batch N (Qwen models only) generates N
requests at once (same benchmark, so the same cap; left padding; each answer cut at its first stop token). Greedy
answers can differ slightly from one-at-a-time ones (padding changes bf16 numerics). It is used for scoring only after
its agreement test (learnability/README.md) and only when every endpoint in a comparison is generated the same way.
"""
import argparse, json, os, sys, time
from pathlib import Path

PROJECT = Path(os.environ.get('GLC_PROJECT_ROOT', Path(__file__).resolve().parents[3]))
QB = PROJECT / 'runs/quick_bench_20260924_001'
sys.path.insert(0, str(PROJECT))
from src import standard_benchmarks as b  # noqa: E402

PANELS = {'data/requests.json': 'q25_s2500_4', 'data/requests_8suite.json': 'q35_main_s5000_8suite'}
REASONING_LINE = ('Think step by step first. Then end your response with a final line of the form "Answer: <answer>", '
                  'where the answer follows this instruction: {instruction}')
BRIEF_REASONING_LINE = ('If helpful, think briefly in 1-2 short sentences first; otherwise answer directly. '
                        'End your response with a final line "Answer: <answer>" strictly following: {instruction}')
CONF_TOKENS = 256
ELEVEN = ('pope', 'hallusionbench', 'mmbench', 'mathvista', 'ai2d', 'aokvqa', 'chartqa', 'cvbench', 'mmmu', 'mmstar', 'realworldqa')


def main():
    import torch
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True); p.add_argument('--adapter'); p.add_argument('--endpoint', required=True)
    p.add_argument('--out', required=True, type=Path); p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1)
    p.add_argument('--suites', default=','.join(ELEVEN)); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--reasoning', action='store_true'); p.add_argument('--brief_reasoning', action='store_true')
    p.add_argument('--max_new_tokens', type=int, default=0)
    p.add_argument('--system_prompt_file'); p.add_argument('--redo_cutoff', type=Path)
    p.add_argument('--requests', type=Path, help='custom request file (opt-in; see docstring)'); p.add_argument('--cap', type=int, default=1024)
    p.add_argument('--batch', type=int, default=1, help='requests per generate call (opt-in; see docstring)')
    p.add_argument('--confidence', type=Path, help='stored answers to score for confidence (opt-in; see docstring)')
    a = p.parse_args()
    suites = set(a.suites.split(','))
    rows, caps, roots = [], {}, {}
    for req, panel in PANELS.items():
        cfg = json.loads((QB / 'panels' / panel / 'config.json').read_text())
        caps.update(cfg['token_caps']); roots.update(cfg['image_roots'])
        rows += [r for r in json.loads((QB / req).read_text()) if r['dataset'] in suites]
    if a.requests:  # custom rows instead of the benchmark requests (same prompt assembly, decoding and stops)
        rows = json.loads(a.requests.read_text())
        assert not set(r['dataset'] for r in rows) & set(ELEVEN), 'custom requests must not reuse benchmark names'
        caps.update({r['dataset']: a.cap for r in rows}); roots.update({r['dataset']: '/' for r in rows})
    if a.reasoning or a.brief_reasoning:  # same requests; only the final answer-format line changes
        assert not (a.reasoning and a.brief_reasoning)
        tmpl = BRIEF_REASONING_LINE if a.brief_reasoning else REASONING_LINE
        def reason(q):
            head, _, last = q.rstrip().rpartition('\n')
            assert last.startswith(('Answer', 'Please answer')), last  # RealWorldQA: 'Please answer directly ...'
            return head + '\n' + tmpl.format(instruction=last)
        rows = [dict(r, question=reason(r['question'])) for r in rows]
    system_prompt = Path(a.system_prompt_file).read_text().strip() if a.system_prompt_file else None
    if a.redo_cutoff:
        assert a.max_new_tokens, '--redo_cutoff needs --max_new_tokens'
        cut, seen = set(), set()
        for f in sorted(a.redo_cutoff.glob('shard_*.jsonl')):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                seen.add(r['request_id'])
                if not r['finished']:
                    cut.add(r['request_id'])
        assert all(r['request_id'] in seen for r in rows), f'{a.redo_cutoff} lacks answers for the chosen suites'
        rows = [r for r in rows if r['request_id'] in cut]
    stored = {}
    if a.confidence:
        assert not (a.redo_cutoff or a.reasoning or a.requests or system_prompt), '--confidence reads plain direct answers only'
        for f in sorted(a.confidence.glob('shard_*.jsonl')):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                stored[r['request_id']] = r
        assert all(r['request_id'] in stored for r in rows), f'{a.confidence} lacks answers for the chosen suites'
    rows = [r for k, r in enumerate(rows) if k % a.shards == a.shard]
    if a.limit:
        rows = rows[:a.limit]
    out = a.out / a.endpoint; out.mkdir(parents=True, exist_ok=True)
    done = set()
    for old in out.glob('shard*.jsonl'):
        for line in old.read_text().splitlines():
            try:
                done.add(json.loads(line)['request_id'])
            except ValueError:
                pass
    todo = [r for r in rows if r['request_id'] not in done]
    print(json.dumps(dict(endpoint=a.endpoint, total=len(rows), todo=len(todo), transformers=transformers.__version__)), flush=True)
    if not todo:
        return
    config = transformers.AutoConfig.from_pretrained(a.base, local_files_only=True)
    cls = getattr(transformers, config.architectures[0])
    model = cls.from_pretrained(a.base, local_files_only=True, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}).eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
        # PEFT skips keys it cannot match without an error (EvoLMM's nested 'base_model.model.' prefix, 5 Oct 2026):
        # every trained adapter has nonzero lora_B somewhere, so an all-zero B means nothing was loaded.
        lora_b = [p for n, p in model.named_parameters() if '.lora_B.' in n]  # (not `b`: that is the benchmark module)
        assert lora_b and any(bool(p.detach().abs().max() > 0) for p in lora_b), f'adapter weights not loaded: {a.adapter}'
    # transformers 5 probes a Mistral tokenizer backend whose import fails on the container's older mistral_common;
    # the same shim as src/standard_benchmarks.py (no effect under transformers 4, which has no such mapping).
    import transformers.processing_utils as pu
    mapping = getattr(pu, 'MODALITY_TO_BASE_CLASS_MAPPING', {})
    old = mapping.get('tokenizer')
    if old == ('PreTrainedTokenizerBase', 'MistralCommonBackend'):
        mapping['tokenizer'] = ('PreTrainedTokenizerBase', None)
    try:
        processor = transformers.AutoProcessor.from_pretrained(a.base, local_files_only=True)
    finally:
        if old is not None:
            mapping['tokenizer'] = old
    qwen = config.model_type.startswith('qwen')
    if qwen:
        size = dict(processor.image_processor.size); size['longest_edge'] = b.PIXELS
        processor.image_processor.size = type(processor.image_processor.size)(**size)
    if config.model_type == 'internvl':  # InternVL's own inference tiles each image (up to max_patches=12 tiles of 448 px);
        processor.image_processor.crop_to_patches = True  # the HF config ships with tiling off (user decision, 12 Nov 2026)
    tok = processor.tokenizer
    if qwen:
        stops = sorted({tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')})
    else:
        eos = model.generation_config.eos_token_id
        ids = (list(eos) if isinstance(eos, (list, tuple)) else [eos]) + [tok.eos_token_id]
        vocab = tok.get_vocab()
        ids += [vocab[t] for t in ('<end_of_turn>', '<|im_end|>', '<|endoftext|>') if t in vocab]
        stops = sorted({i for i in ids if i is not None})
    (out / 'model_info.json').write_text(json.dumps(dict(
        base=a.base, adapter=a.adapter, model_type=config.model_type, architecture=config.architectures[0],
        qwen_path=qwen, stops=stops, stop_tokens=tok.convert_ids_to_tokens(stops),
        image_processor=type(processor.image_processor).__name__, image_size=str(processor.image_processor.size),
        crop_to_patches=getattr(processor.image_processor, 'crop_to_patches', None), max_patches=getattr(processor.image_processor, 'max_patches', None),
        transformers=transformers.__version__, reasoning=a.reasoning, max_new_tokens=a.max_new_tokens or None,
        redo_cutoff=str(a.redo_cutoff) if a.redo_cutoff else None,
        confidence=str(a.confidence) if a.confidence else None, conf_tokens=CONF_TOKENS if a.confidence else None,
        system_prompt=system_prompt, example_question=todo[0]['question'][-400:], batch=a.batch), indent=1))
    if a.batch > 1:
        assert qwen and not a.confidence and system_prompt is None, '--batch: Qwen, plain generation only'
        generate_batched(a, model, processor, tok, stops, caps, roots, todo, out)
        return
    cfg_images = dict(image_roots=roots)
    started = time.monotonic()
    path = out / f'shard_{a.shard:02d}_of_{a.shards:02d}.jsonl'
    with path.open('a', buffering=1) as stream, torch.no_grad():
        for k, row in enumerate(todo):
            images = b.load_images(cfg_images, row, {})
            try:
                if system_prompt is None:
                    encoded, _, _ = b.encode_public(processor, row, images)
                else:  # encode_public plus one system message
                    spec = b.content_spec(row['question'], sorted(images))
                    content = [dict(type='image', image=images[q['slot']]) if q['type'] == 'image'
                               else dict(type='text', text=q['text']) for q in spec]
                    msgs = [dict(role='system', content=[dict(type='text', text=system_prompt)]), dict(role='user', content=content)]
                    rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    encoded = processor(text=[rendered], images=[images[q['slot']] for q in spec if q['type'] == 'image'], return_tensors='pt')
            finally:
                for im in images.values():
                    im.close()
            encoded = {key: (v.to('cuda:0', dtype=torch.bfloat16) if not qwen and v.is_floating_point() else v.to('cuda:0'))
                       for key, v in encoded.items()}
            if a.confidence:
                stream.write(json.dumps(confidence(model, tok, encoded, stored[row['request_id']], row, a.endpoint)) + '\n')
                if k % 200 == 0:
                    print(json.dumps(dict(done=k + 1, of=len(todo), sec=round(time.monotonic() - started, 1))), flush=True)
                continue
            result = model.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=a.max_new_tokens or caps[row['dataset']],
                                    eos_token_id=stops, pad_token_id=tok.pad_token_id or stops[0])
            ids = result[0, encoded['input_ids'].shape[1]:].tolist()
            stream.write(json.dumps(dict(request_id=row['request_id'], dataset=row['dataset'], endpoint=a.endpoint,
                                         text=tok.decode(ids, skip_special_tokens=True), n_tokens=len(ids),
                                         finished=bool(ids) and ids[-1] in stops, job=os.environ.get('SLURM_JOB_ID'))) + '\n')
            if k % 200 == 0:
                print(json.dumps(dict(done=k + 1, of=len(todo), sec=round(time.monotonic() - started, 1))), flush=True)
    print(json.dumps(dict(status='COMPLETE', shard=a.shard, sec=round(time.monotonic() - started, 1))), flush=True)


def generate_batched(a, model, processor, tok, stops, caps, roots, todo, out):
    """--batch N: same requests, prompts, images, caps and stops as the default path, N requests per generate call."""
    import torch
    tok.padding_side = 'left'
    cfg_images = dict(image_roots=roots); started = time.monotonic(); n_done = 0
    groups = {}
    for row in todo:  # one benchmark per call, so one cap per call; file order kept within a benchmark
        groups.setdefault(row['dataset'], []).append(row)
    path = out / f'shard_{a.shard:02d}_of_{a.shards:02d}.jsonl'
    with path.open('a', buffering=1) as stream, torch.no_grad():
        for d, rows in groups.items():
            for i in range(0, len(rows), a.batch):
                chunk = rows[i:i + a.batch]; texts, imgs, opened = [], [], []
                for row in chunk:
                    images = b.load_images(cfg_images, row, {}); opened += list(images.values())
                    spec = b.content_spec(row['question'], sorted(images))
                    content = [dict(type='image', image=images[q['slot']]) if q['type'] == 'image'
                               else dict(type='text', text=q['text']) for q in spec]
                    texts.append(processor.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                                               add_generation_prompt=True, enable_thinking=False))
                    imgs += [images[q['slot']] for q in spec if q['type'] == 'image']
                try:
                    enc = processor(text=texts, images=imgs, padding=True, return_tensors='pt')
                finally:
                    for im in opened:
                        im.close()
                enc = {key: v.to('cuda:0') for key, v in enc.items()}
                result = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=a.max_new_tokens or caps[d],
                                        eos_token_id=stops, pad_token_id=tok.pad_token_id or stops[0])
                L = enc['input_ids'].shape[1]
                for row, seq in zip(chunk, result[:, L:].tolist()):
                    end = next((j for j, t in enumerate(seq) if t in stops), None)
                    ids = seq[:end + 1] if end is not None else seq
                    stream.write(json.dumps(dict(request_id=row['request_id'], dataset=row['dataset'], endpoint=a.endpoint,
                                                 text=tok.decode(ids, skip_special_tokens=True), n_tokens=len(ids),
                                                 finished=end is not None, job=os.environ.get('SLURM_JOB_ID'), batch=a.batch)) + '\n')
                n_done += len(chunk)
                print(json.dumps(dict(done=n_done, of=len(todo), sec=round(time.monotonic() - started, 1))), flush=True)
    print(json.dumps(dict(status='COMPLETE', shard=a.shard, sec=round(time.monotonic() - started, 1))), flush=True)


def confidence(model, tok, encoded, rec, row, endpoint):
    """Label-free confidence of a stored answer: one forward pass over prompt + answer (see docstring)."""
    import torch
    ans = tok(rec['text'], add_special_tokens=False)['input_ids'][:CONF_TOKENS]
    L = encoded['input_ids'].shape[1]; n = len(ans)
    if n:
        extra = torch.tensor([ans], device=encoded['input_ids'].device)
        enc = {}
        for key, v in encoded.items():  # extend every per-token tensor of the prompt by the answer tokens
            if v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == L:
                fill = extra if key == 'input_ids' else torch.ones_like(extra) if key == 'attention_mask' else torch.zeros_like(extra)
                enc[key] = torch.cat([v, fill.to(v.dtype)], 1)
            else:
                enc[key] = v
    else:
        enc = encoded
    logits = model(**enc, logits_to_keep=n + 1).logits[0].float()  # positions L-1 .. L-1+n predict answer tokens 0..n
    lp = torch.log_softmax(logits, -1)
    first = lp[0]; p_top1 = float(first.exp().max())
    out = dict(request_id=row['request_id'], dataset=row['dataset'], endpoint=endpoint, p_top1=p_top1,
               entropy=float(-(first.exp() * first).sum()), n_scored=n, n_answer=rec['n_tokens'], finished_orig=rec['finished'])
    if n:
        tl = lp[torch.arange(n), torch.tensor(ans, device=lp.device)]
        out.update(p_first=float(tl[0].exp()), mean_lp=float(tl.mean()), min_p=float(tl.exp().min()),
                   top1_is_first=int(first.argmax()) == ans[0])
    else:
        out.update(p_first=None, mean_lp=None, min_p=None, top1_is_first=None)
    return out


if __name__ == '__main__':
    main()
