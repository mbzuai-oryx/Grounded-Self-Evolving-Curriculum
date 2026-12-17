#!/usr/bin/env python3
"""Compile questions with supported answers from component facts, and audit each family's error.

Families (each answer set is computed by a fixed program from frozen-component output):
  absence  "Is there a {c} in the image?"   yes: RT-DETRv2 box >= 0.85;  no: no RT-DETRv2 box >= 0.85 AND OWLv2 max
           score for c below --absent-max (two independent detectors agree it is missing)
  count    "How many {c} are in the image?"  RT-DETRv2 separated instances (1-4) and the same number of OWLv2 boxes
           of c at >= --owl-count-score (two detectors agree on the exact count)
  depth    "Which is closer to the camera: {a} or {b}?"  every a-instance nearer than every b-instance by
           --depth-ratio in Depth Anything V2 relative inverse depth (src.natural_evidence.depth_certificates);
           no a-box may overlap a b-box, and OWLv2 (score >= --owl-count-score) must see the same number of
           instances as RT-DETRv2 for both categories
  ocr_rel  "What text is written directly {above|below|left of|right of} the text "{w}"?"  Florence-2 lines whose
           box lies strictly in that direction and overlaps the anchor's span; one answer per supporting line
  chart    from the DePlot table: highest / lowest label of a column, and "Is {a} greater than {b}?" (yes/no);
           numeric value questions are left out (exact string match on numbers is too brittle); single-series
           tables only, with unique non-empty row and column names

The depth and chart restrictions come from a 70-item visual audit (2 Oct 2026, seed 20261002): every wrong or
ambiguous depth answer had overlapping boxes (held objects, a small object under a large one, stacked
appliances) or a category with missed instances; both wrong chart answers were multi-series charts (2/11;
single-series 0/29). They are checked on a fresh sample, not on the audited items.

Audits (annotations used only to measure error, never as targets): absence, count and depth-free families on
coco_eval against COCO val2017; OCR and chart have no annotation in our pools and are reported unaudited.

  python3 -m src.component_questions compile --facts DIR --pool P --out FILE
  python3 -m src.component_questions audit --facts DIR [--coco instances_val2017.json]
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from . import natural_evidence as ev

ROOT = Path(__file__).resolve().parents[1]
YESNO = ['yes', 'no']


def load(facts_dir, component, pool):
    rows = {}
    for f in sorted((Path(facts_dir) / component / pool).glob('part_*.jsonl')):
        for line in f.read_text().splitlines():
            d = json.loads(line); rows[d['image_id']] = d
    return rows


def detector_rows(pool, facts_dir=None):
    bank = json.loads((ROOT / 'runs/natural_conjunction_scale_20260922_001/bank.json').read_text())
    if pool in ('coco_train', 'coco_eval'):
        split = 'train' if pool == 'coco_train' else 'eval'
        return {r['image_id']: r for r in bank['images'] if r['split'] == split}, bank['vocabulary']
    # Other COCO pools: facts from the rtdetr component (same detector, threshold and vocabulary as the bank).
    rows = {k: dict(facts=v['facts']) for k, v in load(facts_dir, 'rtdetr', pool).items()}
    assert rows and all(f['label'] in bank['vocabulary'] for r in rows.values() for f in r['facts']), 'rtdetr facts for ' + pool
    return rows, bank['vocabulary']


def task(image_id, family, key, question, answers, vocab):
    return dict(image_id=image_id, family=family, task_id=f'{family}-v1:{key}', query_key=f'{family}-v1:{key}',
                question=question, answers=sorted(set(answers)), admitted_answers=sorted(set(answers)), answer_vocabulary=vocab)


def absence_count(pool, facts_dir, absent_max, owl_count_score, margin=.01):
    det, vocab = detector_rows(pool, facts_dir); owl = load(facts_dir, 'owl', pool); out = []
    for image_id, o in owl.items():
        facts = [f for f in det[image_id]['facts'] if f['score'] >= .85]
        present = Counter(f['label'] for f in facts)
        for c in vocab:
            q = f'Is there a {c} in the image? Answer yes or no.'
            if present[c]:
                out.append(task(image_id, 'absence', json.dumps([c]), q, ['yes'], YESNO))
            elif o['max_score'][c] < absent_max:
                out.append(task(image_id, 'absence', json.dumps([c]), q, ['no'], YESNO))
            if present[c]:
                support = ev.count_certificates(ev.CountQuery(c), facts, vocab, threshold=.85, margin=margin, max_detections=300)
                owl_n = sum(1 for b in o['boxes'] if b['label'] == c and b['score'] >= owl_count_score)
                if support and int(next(iter(support))) == owl_n:
                    out.append(task(image_id, 'count', json.dumps([c]), f'How many {c} are in the image? Answer with a number.',
                                    [next(iter(support))], list(ev.COUNT_ANSWERS)))
    return out


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def depth(pool, facts_dir, ratio, owl_count_score):
    det, vocab = detector_rows(pool, facts_dir); dep = load(facts_dir, 'depth', pool); owl = load(facts_dir, 'owl', pool); out = []
    for image_id, d in dep.items():
        facts = [f for f in det[image_id]['facts'] if f['score'] >= .85]
        # A box with no positive nearness (e.g. sky) leaves its whole category out: no partial orderings.
        unknown = {f['label'] for f in facts if not d['nearness'].get(f['id'], 0) > 0}
        facts = [f for f in facts if f['label'] not in unknown]
        n_det = Counter(f['label'] for f in facts)
        n_owl = Counter(b['label'] for b in owl[image_id]['boxes'] if b['score'] >= owl_count_score)
        for t in ev.enumerate_depth_queries(facts, d['nearness'], vocab, threshold=.85, margin=.01, max_detections=300, depth_ratio=ratio):
            a, b = t['query']['first_category'], t['query']['second_category']
            if any(_overlap(x['box'], y['box']) for x in facts if x['label'] == a for y in facts if y['label'] == b):
                continue  # held, stacked or contained objects: box-median depth does not order them
            if n_owl[a] != n_det[a] or n_owl[b] != n_det[b]:
                continue  # a second detector sees a different number of instances: "every instance" is unsafe
            out.append(dict(t, image_id=image_id, family='depth', task_id=t['query_key'], admitted_answers=list(t['answers'])))
    return out


def _span(quad):
    xs, ys = quad[0::2], quad[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def ocr_rel(pool, facts_dir, margin=.01, max_words=6):
    ocr = load(facts_dir, 'ocr', pool); out = []
    for image_id, d in ocr.items():
        lines = [(l['text'], _span(l['quad'])) for l in d['lines'] if 0 < len(l['text'].split()) <= max_words]
        texts = Counter(t for t, _ in lines)
        for anchor, a in lines:
            if texts[anchor] != 1:
                continue  # the anchor text must be unique in the image
            for name, test in (('above', lambda b: b[3] + margin < a[1] and b[0] < a[2] and a[0] < b[2]),
                               ('below', lambda b: a[3] + margin < b[1] and b[0] < a[2] and a[0] < b[2]),
                               ('to the left of', lambda b: b[2] + margin < a[0] and b[1] < a[3] and a[1] < b[3]),
                               ('to the right of', lambda b: a[2] + margin < b[0] and b[1] < a[3] and a[1] < b[3])):
                answers = [t for t, b in lines if t != anchor and test(b)]
                if answers:
                    q = f'What text is written directly {name} the text "{anchor}"? Answer with the text only.'
                    out.append(task(image_id, 'ocr_rel', json.dumps([anchor, name]), q, answers, None))
    return out


def parse_table(text):
    rows = [[c.strip() for c in r.split('|')] for r in text.replace('<0x0A>', '\n').split('\n') if '|' in r]
    if len(rows) < 3:
        return None
    header, body = rows[0], rows[1:]
    if header and header[0].upper().startswith('TITLE'):
        header, body = body[0], body[1:]
    if not all(header[1:]) or len(set(header[1:])) != len(header) - 1:
        return None  # empty or repeated column name: a question could not say which column it means
    table = {}
    for r in body:
        if len(r) != len(header) or not r[0] or r[0] in table:
            return None  # ragged row, or empty / repeated row label
        try:
            table[r[0]] = [float(re.sub(r'[^0-9.\-]', '', v)) for v in r[1:]]
        except ValueError:
            return None
    return header, table


def chart(pool, facts_dir):
    ch = load(facts_dir, 'chart', pool); out = []
    for image_id, d in ch.items():
        parsed = parse_table(d['table'])
        if not parsed or len(parsed[1]) < 2 or len(parsed[0]) != 2:
            continue  # single-series tables only (DePlot misaligns series in multi-series charts)
        header, table = parsed; labels = list(table)
        for j, column in enumerate(header[1:]):
            values = {l: table[l][j] for l in labels}
            ordered = sorted(values.values())
            if ordered[-1] > ordered[-2]:
                best = max(values, key=values.get)
                out.append(task(image_id, 'chart', json.dumps(['max', column]), f'In the chart, which label has the highest value of "{column}"? Answer with the label only.', [best], labels))
            if ordered[0] < ordered[1]:
                worst = min(values, key=values.get)
                out.append(task(image_id, 'chart', json.dumps(['min', column]), f'In the chart, which label has the lowest value of "{column}"? Answer with the label only.', [worst], labels))
            for x, y in combinations(labels, 2):
                if values[x] != values[y]:
                    out.append(task(image_id, 'chart', json.dumps(['gt', column, x, y]),
                                    f'In the chart, is the value of "{column}" for "{x}" greater than for "{y}"? Answer yes or no.',
                                    ['yes' if values[x] > values[y] else 'no'], YESNO))
    return out


def audit(facts_dir, coco_path, absent_max, owl_count_score, ratio):
    from .component_error import COCO, coco_facts
    truth = coco_facts(json.loads(Path(coco_path or COCO).read_text()))
    result = {}
    tasks = absence_count('coco_eval', facts_dir, absent_max, owl_count_score)
    for family in ('absence', 'count'):
        c = Counter()
        for t in (x for x in tasks if x['family'] == family):
            cat = json.loads(t['task_id'].split(':', 1)[1])[0]
            n = sum(f['label'] == cat for f in truth.get(int(t['image_id']), []))
            gold = ('yes' if n else 'no') if family == 'absence' else str(n)
            c[f"{t['answers'][0]}_total"] += 1; c[f"{t['answers'][0]}_wrong"] += t['answers'][0] != gold
        result[family] = dict(c, questions=sum(v for k, v in c.items() if k.endswith('_total')),
                              wrong_share=sum(v for k, v in c.items() if k.endswith('_wrong')) / max(1, sum(v for k, v in c.items() if k.endswith('_total'))))
    result['depth'] = dict(questions=len(depth('coco_eval', facts_dir, ratio, owl_count_score)), audit='no depth annotation in COCO; needs a hand check')
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['compile', 'audit']); p.add_argument('--facts', type=Path, required=True)
    p.add_argument('--pool'); p.add_argument('--out', type=Path); p.add_argument('--coco')
    p.add_argument('--absent-max', type=float, default=.05); p.add_argument('--owl-count-score', type=float, default=.30)
    p.add_argument('--depth-ratio', type=float, default=1.25)
    a = p.parse_args()
    if a.mode == 'audit':
        print(json.dumps(audit(a.facts, a.coco, a.absent_max, a.owl_count_score, a.depth_ratio), indent=1)); return
    tasks = []
    if (a.facts / 'owl' / a.pool).is_dir(): tasks += absence_count(a.pool, a.facts, a.absent_max, a.owl_count_score)
    if (a.facts / 'depth' / a.pool).is_dir(): tasks += depth(a.pool, a.facts, a.depth_ratio, a.owl_count_score)
    if (a.facts / 'ocr' / a.pool).is_dir(): tasks += ocr_rel(a.pool, a.facts)
    if (a.facts / 'chart' / a.pool).is_dir(): tasks += chart(a.pool, a.facts)
    a.out.write_text(json.dumps(dict(pool=a.pool, tasks=tasks)))
    print(json.dumps(dict(pool=a.pool, tasks=len(tasks), by_family=dict(Counter(t['family'] for t in tasks)),
                          images=len({t['image_id'] for t in tasks}))))


if __name__ == '__main__':
    main()
