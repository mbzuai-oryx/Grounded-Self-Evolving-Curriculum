#!/usr/bin/env python3
"""Measured error and coverage of each evidence family against COCO annotations.

The reviewers asked how sensitive the method is to the detector's precision.
This script answers the data side with no model calls: for each score
threshold it recompiles every family's questions from the frozen RT-DETRv2
facts of the 2,048 val2017 evaluation photographs in the campaign bank, then
checks every supported answer against COCO's human boxes (non-crowd instances,
strict relations, no margin), exactly as the paper's 10.9% figure was measured
for the conjunction family at threshold 0.85.

Reference handling: instances_val2017.json is the in-domain evaluation
reference.  It is read here only to score compiled answers on the evaluation
split; nothing written by this script is a training input.  The teaching
bank's train and probe photographs come from COCO unlabeled2017, which has no
annotations at all.

Output: results/component_error.json and a printed table.
Run: python3 -m src.component_error [--coco PATH] [--thresholds 0.85 0.9 0.95]
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from . import natural_evidence as ev

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / 'runs/natural_conjunction_scale_20260922_001/bank.json'
COCO = Path(os.environ.get('GLC_COCO_VAL_ANNOTATIONS', ROOT / 'data/coco/annotations/instances_val2017.json'))


def coco_facts(coco):
    """image id -> COCO non-crowd instances as normalized xyxy detections with score 1."""
    names = {c['id']: c['name'] for c in coco['categories']}
    sizes = {i['id']: (i['width'], i['height']) for i in coco['images']}
    facts = defaultdict(list)
    for a in coco['annotations']:
        if a['iscrowd']:
            continue
        w, h = sizes[a['image_id']]
        x, y, bw, bh = a['bbox']
        box = (max(0., x / w), max(0., y / h), min(1., (x + bw) / w), min(1., (y + bh) / h))
        if box[0] < box[2] and box[1] < box[3]:
            facts[a['image_id']].append(dict(id='coco:%d' % a['id'], label=names[a['category_id']], box=box, score=1.))
    return facts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--coco', type=Path, default=COCO)
    p.add_argument('--thresholds', type=float, nargs='+', default=[.85, .9, .95])
    p.add_argument('--count-margin', type=float, default=.01)
    p.add_argument('--count-min-area', type=float, default=0., help='drop count questions with any counted box below this normalized area')
    p.add_argument('--count-max', type=int, default=len(ev.COUNT_ANSWERS), help='drop count questions with more instances than this')
    a = p.parse_args()
    bank = json.loads(BANK.read_text())
    vocab = tuple(bank['vocabulary'])
    contract = bank['compiler_contract']
    directions = [tuple(x) for x in contract['direction_pairs']]
    truth = coco_facts(json.loads(a.coco.read_text()))
    evaluation = [row for row in bank['images'] if row['split'] == 'eval']
    assert len(evaluation) == 2048 and set(vocab) == {c for facts in truth.values() for c in {f['label'] for f in facts}} | set(vocab)
    # Component rules are chosen on the development half of the evaluation photographs (image-id hash) and
    # reported on the confirmation half, so a rule is never selected on the photos it is reported on.
    halves = {row['image_id']: 'development' if int(hashlib.sha256(('component-error|' + row['image_id']).encode()).hexdigest(), 16) % 2 == 0
              else 'confirmation' for row in evaluation}
    result = dict(schema='component-error-v2', bank=str(BANK.relative_to(ROOT)), evaluation_photos=len(evaluation),
                  halves=dict(Counter(halves.values())), count_rule=dict(margin=a.count_margin, min_area=a.count_min_area, maximum=a.count_max),
                  reference='COCO val2017 non-crowd instances, strict relations, margin 0', thresholds={})
    for t in a.thresholds:
        conj = Counter(); count = Counter(); count_errors = Counter(); conj_images = set(); count_images = set()
        half_count = {h: Counter() for h in ('development', 'confirmation')}; multi = Counter(); multi_images = set()
        for row in evaluation:
            image = int(row['image_id']); facts = row['facts']; coco = truth.get(image, []); half = halves[row['image_id']]
            for q in ev.enumerate_conjunction_queries(facts, vocab, threshold=t, margin=contract['margin'],
                                                      max_detections=contract['max_detections'], direction_pairs=directions):
                conj_images.add(image); conj['questions'] += 1
                query = ev.ConjunctionQuery.from_dict(q['query'])
                supported = ev.conjunction_certificates(query, coco, vocab, threshold=0., margin=0., max_detections=10000) if coco else {}
                for answer in q['answers']:
                    conj['supported_answers'] += 1
                    conj['wrong_supported_answers'] += answer not in supported
            # Monotone multiplicity family (the original grammar's any_count/region_count queries): a category with at
            # least k pairwise separated instances.  Support only grows with facts, so its error is the false-box rate.
            for k in (2, 3):
                for region in ('any', 'upper', 'lower'):
                    query = ev.Query(k, region, None, None)
                    support = ev.certificates(query, facts, vocab, threshold=t, margin=a.count_margin, max_detections=contract['max_detections'])
                    if not support:
                        continue
                    reference = ev.certificates(query, coco, vocab, threshold=0., margin=0., max_detections=10000) if coco else {}
                    multi['questions'] += 1; multi_images.add(image)
                    for answer in support:
                        multi['supported_answers'] += 1; multi['wrong_supported_answers'] += answer not in reference
                        multi[f'k={k}'] += 1; multi[f'k={k} wrong'] += answer not in reference
            by_id = {f['id']: f for f in facts}
            for q in ev.enumerate_count_queries(facts, vocab, threshold=t, margin=a.count_margin,
                                                max_detections=contract['max_detections']):
                category = q['query']['category']; n = int(q['answers'][0])
                boxes = [by_id[i]['box'] for i in q['certificates'][q['answers'][0]][0]['subject_ids']]
                if n > a.count_max or any((b[2] - b[0]) * (b[3] - b[1]) < a.count_min_area for b in boxes):
                    continue
                count_images.add(image); count['questions'] += 1
                true_n = sum(f['label'] == category for f in coco)
                count['correct'] += n == true_n; half_count[half]['questions'] += 1; half_count[half]['correct'] += n == true_n
                count_errors['under (missed instances)' if true_n > n else 'over (spurious/split boxes)' if true_n < n else 'exact'] += 1
                count[f'n={n}'] += 1; count[f'n={n} correct'] += n == true_n
        result['thresholds'][str(t)] = dict(
            conjunction=dict(photos=len(conj_images), questions=conj['questions'], supported_answers=conj['supported_answers'],
                             wrong_supported_answers=conj['wrong_supported_answers'],
                             wrong_share=conj['wrong_supported_answers'] / max(conj['supported_answers'], 1)),
            multiplicity=dict(photos=len(multi_images), questions=multi['questions'], supported_answers=multi['supported_answers'],
                              wrong_supported_answers=multi['wrong_supported_answers'],
                              wrong_share=multi['wrong_supported_answers'] / max(multi['supported_answers'], 1),
                              by_k={str(k): dict(supported_answers=multi[f'k={k}'], wrong=multi[f'k={k} wrong']) for k in (2, 3)}),
            count=dict(photos=len(count_images), questions=count['questions'], correct=count['correct'],
                       error_share=1 - count['correct'] / max(count['questions'], 1),
                       halves={h: dict(questions=c['questions'], error_share=1 - c['correct'] / max(c['questions'], 1)) for h, c in half_count.items()},
                       by_answer={f'{n}': dict(questions=count[f'n={n}'], correct=count[f'n={n} correct'])
                                  for n in range(1, len(ev.COUNT_ANSWERS) + 1) if count[f'n={n}']},
                       errors=dict(count_errors)))
    out = ROOT / ('results/component_error.json' if a.count_min_area == 0 and a.count_max == len(ev.COUNT_ANSWERS)
                  else f'results/component_error_area{a.count_min_area:g}_max{a.count_max}.json')
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(f"-> {out.relative_to(ROOT)}")
    print('threshold  conjunction: photos questions supported wrong(share)   count: photos questions error(share)')
    for t, r in result['thresholds'].items():
        c, n, m = r['conjunction'], r['count'], r['multiplicity']
        print(f"{t:>9}  multiplicity (at least k, monotone): photos {m['photos']} questions {m['questions']} supported {m['supported_answers']} "
              f"wrong {m['wrong_supported_answers']} ({m['wrong_share']:.3f}) by k {m['by_k']}")
        print(f"{t:>9}  {c['photos']:6d} {c['questions']:9d} {c['supported_answers']:9d} {c['wrong_supported_answers']:5d} ({c['wrong_share']:.3f})"
              f"   {n['photos']:6d} {n['questions']:9d} {n['questions'] - n['correct']:5d} ({n['error_share']:.3f})  {n['errors']}")


if __name__ == '__main__':
    main()
