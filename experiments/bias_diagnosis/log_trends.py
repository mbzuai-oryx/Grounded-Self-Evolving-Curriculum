"""A2: trends in the four EvoLMM training logs, with block-bootstrap 95% CIs.

Resumed runs log some steps twice; the LAST copy of each step is the trajectory that continued, so it is kept.
The solver's EMA baseline (momentum 0.9, one update per sample, as in train.py) is replayed from the logged soft rewards
to recover each sample's advantage (exact up to the baseline restored at each resume, which the replay also carries).
    python3 experiments/bias_diagnosis/log_trends.py runs/bias_diagnosis/evolmm_iterlogs > results/bias_log_trends.json
"""
import json, random, re, sys
from pathlib import Path

BIN, BLOCK, BOOT = 500, 50, 4000
RUNS = {'q35_6k': 'evolmm6k_q35_s42', 'q3vl_6k': 'evolmm6k_q3vl_s42', 'q25_6k': 'evolmm6k_q25_s42',
        'q25_16k': 'evolmm_q25_s42'}


def load(path):
    by = {}
    for line in open(path):
        r = json.loads(line); by[r['step']] = r
    return [by[s] for s in sorted(by)]


def ci(vals, rng):
    """Mean and 95% CI by resampling consecutive BLOCK-step blocks."""
    blocks = [vals[i:i + BLOCK] for i in range(0, len(vals), BLOCK)]
    ms = sorted(sum(sum(b) for b in s) / sum(len(b) for b in s)
                for s in ([rng.choice(blocks) for _ in blocks] for _ in range(BOOT)))
    return [round(sum(vals) / len(vals), 4), round(ms[int(.025 * BOOT)], 4), round(ms[int(.975 * BOOT)], 4)]


def features(rows):
    base, out = 0.0, []
    for r in rows:
        adv = []
        for x in r['solver_rewards_soft']:
            adv.append(x - base); base = 0.9 * base + 0.1 * x
        q = r['proposer_question']; h = r['entropy_nats']
        out.append(dict(step=r['step'], unanimous=float(r['maj_frac'] == 1.0), entropy=h,
                        in_band=float(0.5 <= h <= 1.3), proposer_reward=r['proposer_reward_gauss'],
                        q_words=len(q.split()), tag_leak=float('<' in q or '>' in q),
                        how_many=float(bool(re.match(r'\s*how many', q.lower()))),
                        yes_no=float(bool(re.match(r'\s*(is|are|does|do|can|was|were|has|have)\b', q.lower()))),
                        adv_unanimous=sum(adv) / len(adv) if r['maj_frac'] == 1.0 else None,
                        adv_unanimous_positive=float(sum(adv) > 0) if r['maj_frac'] == 1.0 else None))
    return out


def main(root):
    rng = random.Random(0); res = {}
    for name, d in RUNS.items():
        f = features(load(Path(root) / d / 'iter_log.jsonl'))
        bins = []
        for b0 in range(0, f[-1]['step'], BIN):
            part = [x for x in f if b0 < x['step'] <= b0 + BIN]
            if len(part) < BLOCK:
                continue
            row = dict(steps=f'{b0 + 1}-{b0 + BIN}', n=len(part))
            for k in ('unanimous', 'entropy', 'in_band', 'proposer_reward', 'q_words', 'tag_leak', 'how_many', 'yes_no'):
                row[k] = ci([x[k] for x in part], rng)
            u = [x for x in part if x['adv_unanimous'] is not None]
            row['unanimous_mean_advantage'] = round(sum(x['adv_unanimous'] for x in u) / len(u), 4) if u else None
            row['unanimous_share_positive_advantage'] = round(sum(x['adv_unanimous_positive'] for x in u) / len(u), 4) if u else None
            bins.append(row)
        third = len(f) // 3; first, last = f[:third], f[-third:]
        delta = {}
        for k in ('unanimous', 'proposer_reward', 'in_band', 'entropy'):
            a, b = [x[k] for x in first], [x[k] for x in last]
            ba = [a[i:i + BLOCK] for i in range(0, len(a), BLOCK)]; bb = [b[i:i + BLOCK] for i in range(0, len(b), BLOCK)]
            ds = sorted(sum(sum(x) for x in sb) / sum(len(x) for x in sb) - sum(sum(x) for x in sa) / sum(len(x) for x in sa)
                        for sa, sb in (([rng.choice(ba) for _ in ba], [rng.choice(bb) for _ in bb]) for _ in range(BOOT)))
            delta[k] = [round(sum(b) / len(b) - sum(a) / len(a), 4), round(ds[int(.025 * BOOT)], 4), round(ds[int(.975 * BOOT)], 4)]
        res[name] = dict(steps=len(f), last_minus_first_third=delta, bins=bins)
    res['note'] = ('q25_6k shares its first 3,000 steps with q25_16k (same seed, same data, deterministic order); '
                   'they are not independent runs before step 3,000.')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
