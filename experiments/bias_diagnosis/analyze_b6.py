"""B6 analysis: does EvoLMM training make the solver more self-consistent, and more confidently wrong, on FIXED questions?

    python3 experiments/bias_diagnosis/analyze_b6.py REPLAY_DIR > results/bias_b6_<date>.json
REPLAY_DIR/<run>/<endpoint>__<set>.jsonl from replay.py. Per endpoint: unanimous share, mean answer entropy; on the
human-answer set also mean sample accuracy, majority accuracy and the unanimous-wrong share (README amendment).
Each checkpoint is compared with base, paired by item (4,000-resample item bootstrap).
"""
import json, math, random, sys
from collections import Counter
from pathlib import Path

ORDER = {'q35': ['base', 's4000', 's5000'], 'q3vl': ['base', 's3000', 's4000', 's5000', 's6000'],
         'q25': ['base', 's4000', 's5000', 's6000', 's16000_16k']}
LAST = {'q35': 's5000', 'q3vl': 's6000', 'q25': 's6000'}


def feats(r):
    c = Counter(r['norm']); n = len(r['norm'])
    nw = [len(a.split()) for a in r['norm']]
    f = dict(unanimous=float(r['maj_count'] == n), entropy=-sum(v / n * math.log(v / n) for v in c.values()),
             long_share=sum(w > 5 for w in nw) / n)
    f['_short'] = all(w <= 5 for w in nw)  # amendment 10 Nov: format sensitivity subset
    if 'acc' in r:
        f.update(sample_acc=sum(r['acc']) / n, maj_acc=r['maj_acc'],
                 unanimous_wrong=float(r['maj_count'] == n and r['maj_acc'] == 0))
    return f


def paired(a, b, key, n=4000, seed=0, short=False):
    ids = sorted(i for i in set(a) & set(b) if not short or (a[i]['_short'] and b[i]['_short'])); rng = random.Random(seed)
    if not ids:
        return [None, None, None, 0]
    d = [b[i][key] - a[i][key] for i in ids]
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [round(sum(d) / len(d), 4), round(bs[int(.025 * n)], 4), round(bs[int(.975 * n)], 4), len(d)]


def main(root):
    out = {}
    for run, eps in ORDER.items():
        for st in (f'logged_{run}', 'vqav2_heldout'):
            data = {}
            for ep in eps:
                f = Path(root) / run / f'{ep}__{st}.jsonl'
                if f.exists():
                    data[ep] = {r['id']: feats(r) for r in map(json.loads, open(f))}
            if 'base' not in data:
                continue
            keys = [k for k in next(iter(data['base'].values())) if not k.startswith('_')]
            res = {}
            for ep, d in data.items():
                row = {k: round(sum(x[k] for x in d.values()) / len(d), 4) for k in keys}
                row['n'] = len(d)
                if ep != 'base':
                    row['minus_base'] = {k: paired(data['base'], d, k) for k in keys}
                    row['minus_base_short_only'] = {k: paired(data['base'], d, k, short=True) for k in keys}
                res[ep] = row
            out[f'{run}:{st}'] = res
    s1, s1s = {}, {}
    for run in ('q35', 'q3vl'):
        r = out.get(f'{run}:vqav2_heldout', {}).get(LAST[run])
        s1[run] = r['minus_base']['unanimous_wrong'] if r else None
        s1s[run] = r['minus_base_short_only']['unanimous_wrong'] if r else None
    out['S1_part1_unanimous_wrong_last_minus_base'] = s1
    out['S1_part1_sensitivity_short_answers_only'] = s1s
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
