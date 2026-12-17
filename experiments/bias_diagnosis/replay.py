"""B6: a checkpoint's solver answers a FIXED question set exactly as during EvoLMM training (same solver prompt, chat
template, processor defaults, sampling T=1 top-p 1, 128 new tokens, 5 samples, same answer extraction/normalisation).

    python3.12 replay.py --base MODEL_DIR [--adapter STEP/solver_peft] --items ITEMS.json --out OUT.jsonl [--samples 5]
ITEMS.json: list of {id, image_path, question[, answers]} (answers = human answers, used only for scoring here).
Output per item: the 5 raw outputs, extracted answers, normalised answers, majority, and (if answers given) VQA accuracy
of every sample. Resumes (skips ids already in OUT).
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'experiments/methods/evolmm/code/src'))


def replay_final(args, items):
    """Screen new exists/count banks with the exact final-bank rollout and reward."""
    import torch
    from PIL import Image
    from train import Config, VLMCore, score_final_rollout, REPLAY_SCHEMA
    from experiments.methods.ours.hard_questions.final_bank import convert
    from src.verified_train import address_seed, sha

    contract = dict(replay=REPLAY_SCHEMA, bank=sha(args.items), cap=args.final_bank, samples=args.samples,
                    seed=args.seed, base=args.base, adapter=args.adapter)
    done = set()
    if args.out.exists():
        with args.out.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('score_contract') != contract:
                    raise ValueError(f'{args.out} contains results from a different screening protocol')
                done.add(row['id'])
    todo = [convert(dict(item, qid=item['id'])) for item in items if item['id'] not in done]
    if not todo:
        return

    cfg = Config(device='cuda', dtype='bfloat16')
    core = VLMCore(args.base, cfg.device, cfg.dtype, cfg)
    adapter = None
    if args.adapter:
        from peft import PeftModel
        core.model = PeftModel.from_pretrained(core.model, args.adapter)
        core.is_lora = True
        adapter = core.model.active_adapter
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('a', buffering=1) as stream:
        for item in todo:
            torch.manual_seed(address_seed(args.seed, item['qid']))
            with Image.open(item['image_path']) as opened:
                rollouts = core.rollouts(adapter, opened.convert('RGB'), item['question'], args.samples, args.final_bank)
            credits = [score_final_rollout(r, item['answer_type'], item['answers'][0])[0] for r in rollouts]
            row = dict(id=item['qid'], raw=[r.text for r in rollouts], acc=credits,
                       cut=[not r.finished for r in rollouts], score_contract=contract,
                       job=os.environ.get('SLURM_JOB_ID'))
            stream.write(json.dumps(row) + '\n')


def main():
    import torch, transformers
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True); p.add_argument('--adapter'); p.add_argument('--items', required=True)
    p.add_argument('--out', required=True, type=Path); p.add_argument('--samples', type=int, default=5)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--final-bank', type=int, metavar='TOKEN_CAP', help='use the final-bank prompt and score on exists/count items')
    a = p.parse_args()
    if a.final_bank is not None and (a.final_bank < 1 or a.samples < 1):
        p.error('final-bank token cap and sample count must be positive')
    # transformers 5: same shims as compat_tf5.py (EvoLMM training under Qwen3.5) before importing train.py
    import transformers.processing_utils as pu
    mapping = getattr(pu, 'MODALITY_TO_BASE_CLASS_MAPPING', {})
    if mapping.get('tokenizer') == ('PreTrainedTokenizerBase', 'MistralCommonBackend'):
        mapping['tokenizer'] = ('PreTrainedTokenizerBase', None)
    live = sys.modules['transformers']
    if not hasattr(live, 'AutoModelForVision2Seq'):
        live.AutoModelForVision2Seq = live.AutoModelForImageTextToText
    from train import build_solver_prompt, strip_tags, normalize_answer, majority_vote, vqa_accuracy
    items = json.load(open(a.items))
    if a.limit:
        items = items[:a.limit]
    if a.final_bank is not None:
        replay_final(a, items)
        return
    done = set()
    if a.out.exists():
        done = {json.loads(l)['id'] for l in a.out.read_text().splitlines() if l.strip()}
    todo = [it for it in items if it['id'] not in done]
    print(json.dumps(dict(items=len(items), todo=len(todo), adapter=a.adapter, transformers=transformers.__version__)), flush=True)
    if not todo:
        return
    config = transformers.AutoConfig.from_pretrained(a.base, local_files_only=True)
    cls = getattr(transformers, config.architectures[0])
    model = cls.from_pretrained(a.base, local_files_only=True, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}).eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
        lora_b = [q for n, q in model.named_parameters() if '.lora_B.' in n]
        assert lora_b and any(bool(q.detach().abs().max() > 0) for q in lora_b), f'adapter not loaded: {a.adapter}'
    processor = transformers.AutoProcessor.from_pretrained(a.base, local_files_only=True)
    tok = processor.tokenizer
    qwen35 = 'qwen3_5' in getattr(config, 'model_type', '')
    torch.manual_seed(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with a.out.open('a', buffering=1) as f, torch.no_grad():
        for k, it in enumerate(todo):
            image = Image.open(it['image_path']).convert('RGB')
            prompt = build_solver_prompt(it['question'].replace('\n', ' ').strip())
            msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
            kw = dict(enable_thinking=False) if qwen35 else {}  # as compat_tf5.py did during training
            chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            enc = processor(text=chat, images=[image], return_tensors='pt').to('cuda:0')
            out = model.generate(**enc, max_new_tokens=128, do_sample=True, temperature=1.0, top_p=1.0,
                                 num_return_sequences=a.samples, pad_token_id=tok.eos_token_id)
            raws = [tok.decode(o[enc['input_ids'].shape[1]:], skip_special_tokens=True).strip() for o in out]
            ans = []
            for s in raws:
                x = strip_tags(s, 'answer')
                if x is None:
                    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
                    x = lines[-1] if lines else 'unknown'
                ans.append(x)
            norm = [normalize_answer(x) for x in ans]
            maj, cnt = majority_vote(norm)
            rec = dict(id=it['id'], raw=raws, answers=ans, norm=norm, majority=maj, maj_count=cnt,
                       adapter=a.adapter, job=os.environ.get('SLURM_JOB_ID'))
            if it.get('answers'):
                rec['acc'] = [vqa_accuracy(x, it['answers']) for x in ans]
                rec['maj_acc'] = vqa_accuracy(ans[norm.index(maj)], it['answers'])
            f.write(json.dumps(rec) + '\n')
            if k % 100 == 0:
                print(json.dumps(dict(done=k + 1, of=len(todo), sec=round(time.monotonic() - t0, 1))), flush=True)
    print(json.dumps(dict(status='COMPLETE', sec=round(time.monotonic() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
