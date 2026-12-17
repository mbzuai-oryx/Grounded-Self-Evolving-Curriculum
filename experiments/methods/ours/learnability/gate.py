#!/usr/bin/env python3
"""Phase B learnability gate (README "Gate" + Phase B amendment; written 27 Nov 2026 before any run reached step 1,500).
Per arm, mean over its seeds; free = non-forced samples; last iter_log row per step, and no step past the last-written
one (the released resume rolls back and re-runs steps; rows beyond the current position are from the discarded run):
  L1 (learns):  chart_arith free accuracy W3 - W1 >= +0.10
  L2 (no harm): photo_exists free accuracy W3 >= .95 AND overall free accuracy W3 >= W1 - .02
W1 = steps 1-100, W3 = steps 1,301-1,500. A run that has not reached step 1,500 is reported as PARTIAL (W3 = its last
200 steps, descriptive only) and never decides the gate.
  python3 gate.py RUN_ROOT [arm ...]        (default arms: the Phase B pbk_* cells)
  python3 gate.py RUN_ROOT --end 500 pbe_freesum   (Phase C, fixed 27 Nov: endpoint 500, W3 = steps 301-500)
"""
import json, os, sys
from collections import defaultdict

ARMS = {'pbk_adasum': [42, 43, 44], 'pbk_freesum': [42, 43, 44], 'pbk_adasum1e4': [42, 43], 'pbk_freesum1e4': [42],
        'pbk_adasum_b0': [42, 43], 'pbk_freesum_b0': [42], 'pbk_adasum_b01': [42], 'pbk_ada': [42, 43], 'pbk_free': [42],
        'pbe_freesum': [45, 46, 47]}


def window_acc(rows, lo, hi):
    acc = defaultdict(list)
    for x in rows:
        if lo <= x['step'] <= hi:
            free = [c for c, f in zip(x['correct'], x['forced']) if not f]
            acc['all'] += free; acc[x['kind']] += free
    return {k: sum(v) / len(v) for k, v in acc.items() if v}


def main():
    args = sys.argv[1:]; end = 1500
    if '--end' in args:
        i = args.index('--end'); end = int(args[i + 1]); del args[i:i + 2]
    root = args[0]; arms = args[1:] or list(ARMS)
    for arm in arms:
        per, full = [], True
        for s in ARMS[arm]:
            p = f'{root}/{arm}_s{s}/iter_log.jsonl'
            if not os.path.exists(p):
                full = False; continue
            rows = {}
            for l in open(p):
                x = json.loads(l); rows[x['step']] = x; cur = x['step']
            rows = [rows[k] for k in sorted(rows) if k <= cur]  # rows past the current step belong to a discarded (rolled-back) run
            rows = [x for x in rows if x['step'] <= end]
            last = rows[-1]['step']; done = last >= end
            full &= done
            w3 = (end - 199, end) if done else (max(1, last - 199), last)
            a1, a3 = window_acc(rows, 1, 100), window_acc(rows, *w3)
            per.append(dict(seed=s, last=last, w3=w3, W1=a1, W3=a3))
            print(f'  {arm}_s{s} last={last} W3={w3} ' + ' '.join(
                f"{k}={a1.get(k, float('nan')):.3f}->{a3.get(k, float('nan')):.3f}" for k in ('all', 'chart_arith', 'photo_exists')))
        if not per:
            print(f'{arm}: no runs'); continue
        m = lambda w, k: sum(r[w][k] for r in per) / len(per)
        d_ar = m('W3', 'chart_arith') - m('W1', 'chart_arith')
        ex3, all1, all3 = m('W3', 'photo_exists'), m('W1', 'all'), m('W3', 'all')
        L1, L2 = d_ar >= 0.10, ex3 >= 0.95 and all3 >= all1 - 0.02
        tag = ('PASS' if L1 and L2 else 'FAIL') if full and len(per) == len(ARMS[arm]) else 'PARTIAL (descriptive)'
        print(f'{arm}: L1 chart_arith {d_ar:+.3f} [{L1}]  L2 photo_exists W3 {ex3:.3f}, all {all1:.3f}->{all3:.3f} [{L2}]  => {tag}')


if __name__ == '__main__':
    main()
