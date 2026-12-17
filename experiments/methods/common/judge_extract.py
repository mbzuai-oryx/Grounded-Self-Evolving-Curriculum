#!/usr/bin/env python3
"""Answer extraction by a judge model (16 Nov 2026; secondary scoring, the rule-based scorers stay the primary result).

The judge reads only the question text (no image), the benchmark's answer-format line and one model response, and
writes the final answer that the response states, in that format, or NONE. It never sees a reference answer and does
not grade: the extracted answer then goes through the unchanged deterministic scorers (score_reasoning.py --judged).
Rules fixed before any judged result:
  * every response of the chosen suites is judged, finished or cut off; the record keeps the source `finished` flag,
    so a judged score can be reported both over all responses and with cut-off responses counted wrong;
  * NONE (or an empty reply) becomes an empty answer, which every scorer counts wrong;
  * the judge decodes greedily, at most 32 new tokens, thinking off.
v3 (17 Nov 2026, user: "local LLM judge as cross-check along with the main scorer, no gaps; if the answer is in a
truncated response the judge can recover it"): prompt UNCHANGED (v2); --long merges the 16k re-run exactly as
score_final.py does (cut-off answers replaced by their 16,384-token answers, same checks); all 11 suites by default;
the full response is shown (v2 kept only the first 1,500 + last 10,500 characters, which could hide a stated answer in
a cut-off response); batches are formed by token count (long responses alone); --select judges listed request ids.

  python3 judge_extract.py --judge PATH --answers DIR [--long DIR] --endpoint NAME --out DIR [--suites a,b]
                           [--shard I --shards N] [--select FILE] [--cutoff_only]
Records: <out>/<endpoint>/shard_II_of_NN.jsonl with request_id, dataset, endpoint, text (extracted answer),
judge_raw, finished (source), n_tokens (source), source_chars, source (orig|16k), prompt_tokens. Resumes: request ids already written are skipped.
"""
import argparse, json, os, re, sys, time
from pathlib import Path

PROJECT = Path(os.environ.get('GLC_PROJECT_ROOT', Path(__file__).resolve().parents[3]))
QB = PROJECT / 'runs/quick_bench_20260924_001'
REQUESTS = ('data/requests.json', 'data/requests_8suite.json')
SUITES = 'pope,hallusionbench,mmbench,mathvista,ai2d,aokvqa,chartqa,cvbench,mmmu,mmstar,realworldqa'
TOKENS_PER_BATCH, MAX_BATCH = 24576, 32  # padded prompt tokens per batch; a longer prompt runs alone
# Prompt v2 (16 Nov 2026, after the GPU test and before any validation run): v1 let the judge finish a cut-off
# MathVista derivation itself (response stopped at "Therefore", judge answered A = 2 x 70). v2 forbids computing,
# completing or guessing; an answer stated as an option's text or value may still be given as that option's letter.
SYSTEM = ('You read another model\'s response to a question and report the final answer that the response gives. '
          'Never work out, complete or guess the answer yourself, and do not correct the response.')
USER = ('Question (the image is not shown):\n{question}\n\nRequired answer format: {instruction}\n\n'
        'Model response:\n<<<\n{response}\n>>>\n\n'
        'What final answer does the model response explicitly state? Reply with only that answer, in the required '
        'format; if the response states it as an option\'s text or value, reply with that option. Do not compute, '
        'complete or infer an answer that the response does not write out. If the response does not explicitly state '
        'a final answer (for example, it stops before reaching one), reply NONE.')


# STRICT mode (v4, 17 Nov 2026; user: "make our judge strict and only extract the clearly stated answers ... include
# that score to the main score"). Only responses cut off at 16,384 tokens. The judge must return the answer AND the
# verbatim sentence that commits to it; verify() then accepts the answer only if that sentence occurs word for word in
# the response, contains the answer, and has no hedging word. Anything else = no answer (wrong).
SYSTEM_STRICT = ('You audit another model\'s response that was cut off at its length limit before it finished. You report '
                 'a final answer only if the response itself clearly commits to it. Never work out, complete, infer or '
                 'guess an answer yourself.')
USER_STRICT = ('Question (the image is not shown):\n{question}\n\nRequired answer format: {instruction}\n\n'
               'Model response (cut off before it finished):\n<<<\n{response}\n>>>\n\n'
               'Find the LAST place where the response clearly commits to a final answer with a definite statement, for '
               'example "The answer is (C)", "Final answer: 12", "\\boxed{{B}}" or "So the correct option is D". Do not '
               'count tentative or exploratory statements (for example with perhaps, maybe, might, possibly, probably, '
               'likely, I guess, let\'s try, assume, suppose, if, seems), options that are only being tested, or an answer '
               'the response later doubts or abandons. If there is no such definite statement, the answer is NONE.\n'
               'Reply in exactly two lines:\nANSWER: <the answer in the required format, or NONE>\n'
               'QUOTE: <the exact sentence from the response that states it, copied character for character, or NONE>')
HEDGE = re.compile(r"\b(perhaps|maybe|might|possibly|probably|likely|guess|assum\w*|suppos\w*|let'?s try|let us try|"
                   r"could|would|seems?|if|unless|not sure|approximately|intended|closest|close to)\b", re.I)


def _norm(t):
    return re.sub(r'\s+', ' ', t.replace('**', '').replace('$', '')).strip()


def verify(response, raw):
    """Strict-mode acceptance. Returns (answer or '', reason)."""
    am = re.search(r'ANSWER:\s*(.*)', raw); qm = re.search(r'QUOTE:\s*(.*)', raw, re.S)
    if not am or not qm:
        return '', 'unparsed'
    ans = am.group(1).strip().strip('`'); quote = qm.group(1).strip().strip('"\'`\u201c\u201d')
    if not ans or ans.upper().strip(' .') == 'NONE':
        return '', 'none'
    if len(_norm(quote)) < 8 or _norm(quote) not in _norm(response):
        return '', 'quote_not_in_response'
    if HEDGE.search(quote):
        return '', 'hedged'
    core = re.sub(r'^\(?([A-J])\)?(?:[.:)]?\s.*)?$', r'\1', ans.strip())  # "(C) 22.6 cm" -> C
    q = _norm(quote)
    if re.fullmatch(r'[A-J]', core):
        ok = re.search(rf'(?<![A-Za-z]){core}(?![A-Za-z])', q) is not None
    else:
        num = re.findall(r'-?\d[\d,]*\.?\d*', core)
        ok = all(n in q or n.replace(',', '') in q.replace(',', '') for n in num) if num else core.lower() in q.lower()
    return (ans, 'accepted') if ok else ('', 'answer_not_in_quote')


def split_question(q):
    """Question body without image placeholders, and its last line (the benchmark's answer-format instruction)."""
    head, _, last = q.rstrip().rpartition('\n')
    return re.sub(r'<image \d+>\s*', '', head).strip(), last.strip()


def merged(orig, long):
    """Answer records with cut-off ones replaced by their 16k re-run (same rules and checks as score_final.build)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import score_final as sf
    o = sf.last_records(orig); assert len(o) == sf.REQUESTS, ('original answers', len(o))
    for r in o.values():
        r['source'] = 'orig'
    if long is None:
        return o
    cut = {k for k, r in o.items() if not r['finished']}; L = sf.last_records(long)
    assert set(L) <= cut, 're-run answers outside the cut-off set'
    assert not cut - set(L), f'{len(cut - set(L))} cut-off answers lack a 16k answer'
    assert all(L[k]['text'].startswith(o[k]['text'][:-1] if o[k]['text'] else '') for k in L), 're-run prefix check'
    for k, r in L.items():
        o[k] = dict(r, source='16k')
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--judge', required=True); p.add_argument('--answers', required=True, type=Path)
    p.add_argument('--long', type=Path); p.add_argument('--select', type=Path)
    p.add_argument('--endpoint', required=True); p.add_argument('--out', required=True, type=Path)
    p.add_argument('--suites', default=SUITES); p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--cutoff_only', action='store_true', help='judge only responses cut off at the answer limit')
    p.add_argument('--strict', action='store_true', help='v4 strict mode: unfinished responses only, verified quote')
    a = p.parse_args()
    if a.strict:
        a.cutoff_only = True
    suites = set(a.suites.split(','))
    prompts = {}
    for req in REQUESTS:
        for r in json.loads((QB / req).read_text()):
            prompts[r['request_id']] = r['question']
    select = set(a.select.read_text().split()) if a.select else None
    rows = sorted((r for k, r in merged(a.answers, a.long).items() if r['dataset'] in suites
                   and not (a.cutoff_only and r['finished']) and (select is None or k in select)),
                  key=lambda r: r['request_id'])
    rows = [r for k, r in enumerate(rows) if k % a.shards == a.shard]
    if a.limit:
        rows = rows[:a.limit]
    out = a.out / a.endpoint; out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob('shard_*.jsonl'):
        for line in f.read_text().splitlines():
            try:
                done.add(json.loads(line)['request_id'])
            except ValueError:
                pass
    todo = [r for r in rows if r['request_id'] not in done]
    print(json.dumps(dict(endpoint=a.endpoint, source=str(a.answers), long=str(a.long), total=len(rows), todo=len(todo))), flush=True)
    if not todo:
        return
    import torch, transformers
    import transformers.processing_utils as pu
    mapping = getattr(pu, 'MODALITY_TO_BASE_CLASS_MAPPING', {})  # same tokenizer-slot shim as eval_peft.py
    if mapping.get('tokenizer') == ('PreTrainedTokenizerBase', 'MistralCommonBackend'):
        mapping['tokenizer'] = ('PreTrainedTokenizerBase', None)
    config = transformers.AutoConfig.from_pretrained(a.judge, local_files_only=True)
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        a.judge, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto').eval()
    processor = transformers.AutoProcessor.from_pretrained(a.judge, local_files_only=True)
    tok = processor.tokenizer; tok.padding_side = 'left'
    stops = sorted({tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')})
    (out / 'judge_info.json').write_text(json.dumps(dict(judge=a.judge, architecture=config.architectures[0],
        transformers=transformers.__version__, system=SYSTEM_STRICT if a.strict else SYSTEM, user=USER_STRICT if a.strict else USER, strict=a.strict, tokens_per_batch=TOKENS_PER_BATCH, max_batch=MAX_BATCH,
        suites=sorted(suites), source=str(a.answers), long=str(a.long) if a.long else None), indent=1))

    def render(r):
        question, instruction = split_question(prompts[r['request_id']])
        sysp, usr = (SYSTEM_STRICT, USER_STRICT) if a.strict else (SYSTEM, USER)
        msgs = [dict(role='system', content=[dict(type='text', text=sysp)]),
                dict(role='user', content=[dict(type='text', text=usr.format(question=question, instruction=instruction,
                                                                                 response=r['text']))])]
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    for r in todo:
        r['prompt'] = render(r); r['prompt_tokens'] = len(tok(r['prompt'])['input_ids'])
    todo.sort(key=lambda r: r['prompt_tokens'])  # similar lengths per batch, less padding
    batches, cur = [], []
    for r in todo:  # sorted ascending, so the padded size of a batch is its last prompt
        if cur and (len(cur) + 1) * r['prompt_tokens'] > TOKENS_PER_BATCH or len(cur) == MAX_BATCH:
            batches.append(cur); cur = []
        cur.append(r)
    batches.append(cur)
    started = time.monotonic(); dev = model.get_input_embeddings().weight.device; n_done = 0
    path = out / f'shard_{a.shard:02d}_of_{a.shards:02d}.jsonl'
    with path.open('a', buffering=1) as stream, torch.no_grad():
        for k, chunk in enumerate(batches):
            enc = tok([r['prompt'] for r in chunk], return_tensors='pt', padding=True).to(dev)
            res = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=192 if a.strict else 32, eos_token_id=stops,
                                 pad_token_id=tok.pad_token_id or stops[0])
            for r, ids in zip(chunk, res[:, enc['input_ids'].shape[1]:].tolist()):
                raw = tok.decode(ids, skip_special_tokens=True).strip()
                ans = '' if raw.upper().strip(' .') in ('NONE', '') else raw
                why = None
                if a.strict:
                    ans, why = verify(r['text'], raw)
                stream.write(json.dumps(dict(request_id=r['request_id'], dataset=r['dataset'], endpoint=a.endpoint, text=ans, verdict=why,
                                             judge_raw=raw, finished=r['finished'], n_tokens=r.get('n_tokens'),
                                             source_chars=len(r['text']), source=r['source'], prompt_tokens=r['prompt_tokens'],
                                             job=os.environ.get('SLURM_JOB_ID'))) + '\n')
            n_done += len(chunk)
            if k % 25 == 0 or chunk[-1]['prompt_tokens'] > 4096:
                print(json.dumps(dict(done=n_done, of=len(todo), batch=len(chunk), max_tokens=chunk[-1]['prompt_tokens'],
                                      sec=round(time.monotonic() - started, 1))), flush=True)
    print(json.dumps(dict(status='COMPLETE', shard=a.shard, sec=round(time.monotonic() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
