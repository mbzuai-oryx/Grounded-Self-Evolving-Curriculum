#!/usr/bin/env python3
"""Paired bootstrap test of a method against its own base model (17 Nov 2026; user: "make sure our evaluation pipeline
is robust", item 1). Design fixed before any result:
  * inputs = the texts score_final.py actually scored (PANEL/outputs/<endpoint>/shard_00_of_01.jsonl), so the test sees
    exactly the headline protocol (16k merged, unfinished = wrong, final-answer rule);
  * per-question credit from score_final.Credits (the headline scorers' own rules); each benchmark's headline metric is
    rebuilt from it and must equal the stored score (checked, else the script stops);
  * resampling unit = question, paired (the same resampled questions for method and base), 10,000 resamples, seed 0;
    MMBench resamples circular groups (CircularEval); CV-Bench resamples within 2D and 3D and keeps their equal-weight
    mean; A-OKVQA uses its eligible rows only (as the official literal metric);
  * reported per benchmark and for the average of 11: difference (method - base), 95% percentile interval, two-sided
    bootstrap p = 2 * min(share <= 0, share >= 0). The average of 11 is the primary test; per-benchmark rows are
    descriptive (11 comparisons, no correction claimed). Headline reporting stays mean +- SD over our seeds.

  python3 paired_test.py PANEL BASE METHOD [METHOD ...] [--out FILE] [--results results/final_answer_scores.json]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_final as sf  # noqa: E402

KEY = dict(pope='pope_acc', hallusionbench='hallusionbench_aacc', mmbench='mmbench_circular', mathvista='mathvista',
           ai2d='ai2d', aokvqa='aokvqa', chartqa='chartqa', cvbench='cvbench', mmmu='mmmu', mmstar='mmstar',
           realworldqa='realworldqa')
B, SEED = 10000, 0


def units(parsers, d, credit):
    """Benchmark -> list of strata, each an array of per-unit credits (the metric = mean over strata of unit means)."""
    q = parsers.q
    if d == 'mmbench':
        g = defaultdict(list)
        for k, c in credit.items():
            g[q.REFS[k]['circular_group']].append(c)
        keys = sorted(g)
        return {'all': (keys, np.array([float(all(v == 1 for v in g[x])) for x in keys]))}
    if d == 'cvbench':
        s = defaultdict(list)
        for k in sorted(credit):
            s[parsers.meta[k]['group']].append(k)
        return {grp: (ks, np.array([credit[k] for k in ks])) for grp, ks in s.items()}
    ks = sorted(credit)
    if d == 'aokvqa':
        ks = [k for k in ks if parsers.aok_eligible[k]]
    return {'all': (ks, np.array([credit[k] for k in ks]))}


def main():
    p = argparse.ArgumentParser(); p.add_argument('panel', type=Path); p.add_argument('base'); p.add_argument('methods', nargs='+')
    p.add_argument('--out', type=Path); p.add_argument('--results', type=Path, default=sf.PROJECT / 'results/final_answer_scores.json')
    a = p.parse_args()
    parsers = sf.Parsers(); cred = sf.Credits(parsers)
    st = parsers.st; refs = st.references()
    rows = sorted([x for x in st.PUBLIC if x['dataset'] == 'aokvqa'], key=lambda r: r['request_id'])
    rr = st.sb._reference_rows('aokvqa', refs['aokvqa'], rows)
    parsers.aok_eligible = {r['request_id']: not ref['difficult_direct_answer'] for r, ref in zip(rows, rr)}
    stored = json.loads(a.results.read_text())['scores']

    def load(ep):
        recs = [json.loads(l) for l in (a.panel / 'outputs' / ep / 'shard_00_of_01.jsonl').read_text().splitlines()]
        c = cred({r['request_id']: (r['dataset'], r['text']) for r in recs}); by = defaultdict(dict)
        for r in recs:
            by[r['dataset']][r['request_id']] = c[r['request_id']]
        U = {d: units(parsers, d, by[d]) for d in KEY}
        for d, strata in U.items():  # the rebuilt headline metric must equal the stored score
            m = 100 * np.mean([v.mean() for _, v in strata.values()])
            assert abs(round(m, 2) - stored[ep][KEY[d]]) < 1e-6, (ep, d, round(m, 2), stored[ep][KEY[d]])
        return U

    base = load(a.base); rng = np.random.default_rng(SEED); out = {}
    for ep in a.methods:
        U = load(ep); res = {}; boot_avg = np.zeros(B); point_avg = 0.0
        for d in KEY:
            diff_boot = np.zeros(B); point = 0.0
            for s, (ks, vb) in base[d].items():
                ks_m, vm = U[d][s]; assert ks_m == ks, (ep, d, 'question sets differ')
                delta = vm - vb; n = len(delta)
                idx = rng.integers(0, n, size=(B, n)) if n * B <= 2e8 else None
                means = delta[idx].mean(1) if idx is not None else np.array([delta[rng.integers(0, n, n)].mean() for _ in range(B)])
                diff_boot += means / len(base[d]); point += delta.mean() / len(base[d])
            diff_boot *= 100; point *= 100
            lo, hi = np.percentile(diff_boot, [2.5, 97.5])
            pv = min(1.0, 2 * min((diff_boot <= 0).mean(), (diff_boot >= 0).mean()))
            res[KEY[d]] = dict(diff=round(point, 2), ci95=[round(lo, 2), round(hi, 2)], p=round(float(pv), 4))
            boot_avg += diff_boot / len(KEY); point_avg += point / len(KEY)
        lo, hi = np.percentile(boot_avg, [2.5, 97.5])
        pv = min(1.0, 2 * min((boot_avg <= 0).mean(), (boot_avg >= 0).mean()))
        res['average_11'] = dict(diff=round(point_avg, 2), ci95=[round(lo, 2), round(hi, 2)], p=round(float(pv), 4))
        out[ep] = res
        print(f"{ep:30s} vs {a.base}: avg11 {res['average_11']}", flush=True)
        for k, v in res.items():
            if k != 'average_11':
                print(f'    {k:22s} {v}')
    if a.out:
        prev = json.loads(a.out.read_text()) if a.out.exists() else {}
        prev.update({f'{ep}__vs__{a.base}': v for ep, v in out.items()})
        a.out.write_text(json.dumps(prev, indent=1) + '\n')


if __name__ == '__main__':
    main()
