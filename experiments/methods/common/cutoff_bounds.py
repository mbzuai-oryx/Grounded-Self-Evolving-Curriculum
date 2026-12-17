#!/usr/bin/env python3
"""Bounds on an endpoint's final score before its 16k re-run (25 Nov 2026, CPU; a preview, never a reported score).

The final score (score_final.py) replaces each answer cut off at its original cap with its 16k re-run answer, and an
answer still unfinished at 16,384 counts as wrong. Whatever the re-run returns, each cut-off answer then earns credit 0
or 1, so the final score lies between
  LOW  = final-answer rule on the original answers, every cut-off answer wrong (score_final.build, no long dir), and
  HIGH = the same, every cut-off answer right.
Each benchmark's metric is rebuilt with paired_test.units (MMBench: a circular group counts only if all copies are
right). If a pre-registered rule gives the same verdict at LOW and at HIGH, the 16k re-run cannot change that verdict.

  python3 cutoff_bounds.py SCRATCH_PANEL NAME=ORIG_DIR [...] [--out FILE]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_final as sf  # noqa: E402
import paired_test as pt  # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument('panel', type=Path); p.add_argument('endpoints', nargs='+')
    p.add_argument('--out', type=Path); a = p.parse_args()
    assert not (a.panel / 'outputs').exists(), f'{a.panel}/outputs exists: use a fresh panel'
    parsers = sf.Parsers(); cred = sf.Credits(parsers); st = parsers.st
    rows = sorted([x for x in st.PUBLIC if x['dataset'] == 'aokvqa'], key=lambda r: r['request_id'])
    rr = st.sb._reference_rows('aokvqa', st.references()['aokvqa'], rows)
    parsers.aok_eligible = {r['request_id']: not ref['difficult_direct_answer'] for r, ref in zip(rows, rr)}
    out = {}
    for spec in a.endpoints:
        name, _, orig = spec.partition('=')
        stats = sf.build(name, orig, None, False, parsers, a.panel)  # merge with no re-run: cut-off answers -> ""
        recs = [json.loads(l) for l in (a.panel / 'outputs' / name / 'shard_00_of_01.jsonl').read_text().splitlines()]
        c = cred({r['request_id']: (r['dataset'], r['text']) for r in recs})
        res = {}
        for tag, cut_credit in (('low', 0.0), ('high', 1.0)):
            by = defaultdict(dict)
            for r in recs:
                by[r['dataset']][r['request_id']] = c[r['request_id']] if r['finished'] else cut_credit
            m = {key: round(100 * float(np.mean([v.mean() for _, v in pt.units(parsers, d, by[d]).values()])), 2)
                 for d, key in pt.KEY.items()}
            m['average_11'] = round(float(np.mean([m[k] for k in pt.KEY.values()])), 2)
            res[tag] = m
        out[name] = dict(res, counts=stats)
        print(name, 'cut', stats['cut_at_original_cap'], 'avg11 low', res['low']['average_11'], 'high',
              res['high']['average_11'], flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
