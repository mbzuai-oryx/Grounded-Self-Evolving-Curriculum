"""B5 judge: label logged training questions with a stronger VLM (Qwen3-VL-32B-Instruct, greedy).

Two separate calls per item so the validity judgment and the judge's own answer are made BEFORE it sees any solver
answer: (1) blind: is the question valid (answerable from the image, one clear short answer, true premise), main
reason if not, and the judge's own answer; (2) is the solver's majority answer correct (CORRECT / WRONG / UNCLEAR).
    python3.12 judge.py --model DIR --items ITEMS.json --out OUT.jsonl [--shard k --shards n]
"""
import argparse, json, os, re, time
from pathlib import Path

P1 = """You are a careful annotator checking a question that was written about this image.
Question: {q}

Step 1. Decide whether the question is VALID: it can be answered from the image alone, it has one clear short answer \
(a word, a number or a short phrase), and its premise matches the image.
If it is not valid, choose the main reason:
AMBIGUOUS = unclear what is asked, or several reasonable readings;
NOT_VISIBLE = the needed information is not visible or cannot be determined from the image;
MULTIPLE = several different answers are equally correct;
FALSE_PREMISE = it assumes something that is not in the image;
MALFORMED = not a proper question (markup, garbage, or not a question).
Step 2. If it is valid, give the correct short answer.
Reply with JSON only: {{"valid": true or false, "reason": "VALID|AMBIGUOUS|NOT_VISIBLE|MULTIPLE|FALSE_PREMISE|MALFORMED", "answer": "short answer or empty"}}"""
P2 = """Question about this image: {q}
Proposed answer: {a}
Is the proposed answer correct for this image? Accept equivalent wording. Reply with one word: CORRECT, WRONG, or UNCLEAR."""


def main():
    import torch, transformers
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--items', required=True); p.add_argument('--out', required=True, type=Path)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    items = [it for k, it in enumerate(json.load(open(a.items))) if k % a.shards == a.shard]
    if a.limit:
        items = items[:a.limit]
    done = {json.loads(l)['id'] for l in a.out.read_text().splitlines() if l.strip()} if a.out.exists() else set()
    todo = [it for it in items if it['id'] not in done]
    print(json.dumps(dict(items=len(items), todo=len(todo))), flush=True)
    if not todo:
        return
    config = transformers.AutoConfig.from_pretrained(a.model, local_files_only=True)
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        a.model, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto').eval()
    proc = transformers.AutoProcessor.from_pretrained(a.model, local_files_only=True)
    tok = proc.tokenizer

    def ask(image, text, n):
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': text}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=chat, images=[image], return_tensors='pt').to(model.device)
        out = model.generate(**enc, do_sample=False, max_new_tokens=n, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    a.out.parent.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    with a.out.open('a', buffering=1) as f, torch.no_grad():
        for k, it in enumerate(todo):
            image = Image.open(it['image_path']).convert('RGB')
            r1 = ask(image, P1.format(q=it['question']), 200)
            m = re.search(r'\{.*\}', r1, re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except ValueError:
                j = {}
            r2 = ask(image, P2.format(q=it['question'], a=it['majority']), 8) if it.get('majority') is not None else ''
            v2 = next((w for w in ('CORRECT', 'WRONG', 'UNCLEAR') if w in r2.upper()), None)
            f.write(json.dumps(dict(id=it['id'], raw1=r1, raw2=r2, valid=j.get('valid'), reason=j.get('reason'),
                                    judge_answer=j.get('answer'), majority_verdict=v2,
                                    job=os.environ.get('SLURM_JOB_ID'))) + '\n')
            if k % 50 == 0:
                print(json.dumps(dict(done=k + 1, of=len(todo), sec=round(time.monotonic() - t0, 1))), flush=True)
    print(json.dumps(dict(status='COMPLETE', sec=round(time.monotonic() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
