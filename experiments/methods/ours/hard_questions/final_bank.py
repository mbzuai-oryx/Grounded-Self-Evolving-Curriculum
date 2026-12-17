#!/usr/bin/env python3
"""Stage B2 (test1_protocol.md, 28 Nov 2026): the stage A banks in the format of the repaired trainer's bank path
(train.py --solver_prompt bank --solver_label final), the same format as runs/medium_bank_20261126/bank.json.

  python3 final_bank.py SRC_DIR OUT_DIR        SRC_DIR = runs/hard_bank_20261121; writes OUT_DIR/bank_{H,R}.json, meta.json
  python3 final_bank.py count SRC_DIR OUT_DIR  stage B3: every count item on a training image (items_all.json, split
                                               train), not selected by pass rate; writes OUT_DIR/bank_count.json, meta.json

Per item, nothing is reselected or dropped; only the format changes:
  question     the stage A question + the medium bank's answer line for that type
               (exists: "Answer the question using a single word or phrase."; count: "Answer the question with a
               single integer number.")
  answer_type  yesno (exists) | number (count); answers = [stage A answer]; kind = exists_yes | exists_no_random |
               exists_no_named | count; qid and image_path unchanged.
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path

LINE = {'yesno': 'Answer the question using a single word or phrase.',
        'number': 'Answer the question with a single integer number.'}


def convert(it):
    fam = it['family']; atype = 'number' if fam == 'count' else 'yesno'
    gold = it['answers'][0]
    assert len(set(it['answers'])) == 1 and '\n' not in it['question'], it
    assert gold.isdigit() if atype == 'number' else gold in ('yes', 'no'), it
    return {'qid': it['qid'], 'kind': fam if fam == 'count' else f'exists_{fam}', 'image_path': it['image_path'],
            'question': f"{it['question']}\n{LINE[atype]}", 'answer_type': atype, 'answers': [gold]}


def count_bank(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    f = src / 'items_all.json'
    items = [convert(dict(it, qid=it['id'])) for it in json.loads(f.read_text())
             if it['family'] == 'count' and it['split'] == 'train']
    assert len({x['qid'] for x in items}) == len(items)
    text = json.dumps(items, indent=0)
    (out / 'bank_count.json').write_text(text)
    meta = dict(source=str(f), source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(text.encode()).hexdigest(), n=len(items),
                answers=dict(sorted(Counter(x['answers'][0] for x in items).items())))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    meta = {}
    for arm in ('H', 'R'):
        f = src / f'bank_{arm}_q35.json'
        items = [convert(it) for it in json.loads(f.read_text())]
        assert len({x['qid'] for x in items}) == len(items)
        text = json.dumps(items, indent=0)
        (out / f'bank_{arm}.json').write_text(text)
        meta[arm] = dict(source=str(f), source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         sha256=hashlib.sha256(text.encode()).hexdigest(), n=len(items),
                         kinds=dict(Counter(x['kind'] for x in items)))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    count_bank(*sys.argv[2:4]) if sys.argv[1] == 'count' else main(*sys.argv[1:3])
