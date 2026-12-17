"""B5 analysis under the pre-registered rules (README.md): judge-vs-audit agreement gate, then P1 and label error.

    python3 experiments/bias_diagnosis/analyze_b5.py JUDGE_DIR > results/bias_b5_20261110.json
Judge labels are used only if agreement with the audit is >= 80% on 'majority correct' and >= 75% on 'valid';
otherwise only audited items are used. Agreement on 'majority correct' is computed over items where the audit gave
CORRECT or WRONG (UNCLEAR excluded) and the judge gave CORRECT or WRONG.
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'runs/bias_diagnosis'
items = {x['id']: x for x in json.load(open(ROOT / 'b5_items.json'))}
judge = {}
for f in Path(sys.argv[1]).glob('judge_shard_*.jsonl'):
    for l in open(f):
        r = json.loads(l); judge[r['id']] = r
aud_ids = [x['id'] for x in json.load(open(ROOT / 'b5_audit_items.json'))]
audit = {i: json.loads(l) for i, l in zip(aud_ids, open(ROOT / 'b5_audit_claude.jsonl'))}


def jvalid(r):
    return r.get('valid') is True and (r.get('reason') in (None, 'VALID'))


def ci(vals, n=4000, seed=0):
    if not vals:
        return [None, None, None, 0]
    rng = random.Random(seed); m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return [round(m, 4), round(bs[int(.025 * n)], 4), round(bs[int(.975 * n)], 4), len(vals)]


def diff_ci(a, b, n=4000, seed=1):
    rng = random.Random(seed); d = sorted(sum(rng.choice(a) for _ in a) / len(a) - sum(rng.choice(b) for _ in b) / len(b)
                                          for _ in range(n))
    return [round(sum(a) / len(a) - sum(b) / len(b), 4), round(d[int(.025 * n)], 4), round(d[int(.975 * n)], 4)]


both = [i for i in aud_ids if i in judge]
agree_valid = [float(jvalid(judge[i]) == (audit[i]['valid'] == 'VALID')) for i in both]
pairs = [(audit[i]['maj'], judge[i]['majority_verdict']) for i in both
         if audit[i]['maj'] in ('CORRECT', 'WRONG') and judge[i]['majority_verdict'] in ('CORRECT', 'WRONG')]
agree_maj = [float(a == j) for a, j in pairs]
gate = dict(items=len(both), valid_agreement=ci(agree_valid), majority_agreement=ci(agree_maj),
            audit_wrong_judge_correct=sum(a == 'WRONG' and j == 'CORRECT' for a, j in pairs),
            audit_correct_judge_wrong=sum(a == 'CORRECT' and j == 'WRONG' for a, j in pairs))
use_judge = bool(agree_maj) and gate['majority_agreement'][0] >= .80 and gate['valid_agreement'][0] >= .75
gate['judge_used'] = use_judge

labels = {}
for i, it in items.items():
    if use_judge and i in judge:
        r = judge[i]; labels[i] = dict(invalid=not jvalid(r), wrong=r['majority_verdict'] == 'WRONG',
                                       correct=r['majority_verdict'] == 'CORRECT')
    elif i in audit:
        a = audit[i]; labels[i] = dict(invalid=a['valid'] != 'VALID', wrong=a['maj'] == 'WRONG', correct=a['maj'] == 'CORRECT')
rows = [dict(items[i], **l) for i, l in labels.items()]
out = dict(gate=gate, source='judge (612)' if use_judge else 'audit only (150)', n=len(rows))
band = [float(r['invalid']) for r in rows if 0.5 <= r['entropy'] <= 1.3]
unan = [float(r['invalid']) for r in rows if r['entropy'] < 1e-9]
d = diff_ci(band, unan)
cb, cu = ci(band), ci(unan)
p1 = 'supported' if d[0] >= .10 and cb[1] > cu[2] else ('rejected' if d[0] <= .03 else 'unresolved')
out['P1'] = dict(invalid_band=cb, invalid_unanimous=cu, difference=d, verdict=p1)
out['invalid_by_stratum'] = {s: ci([float(r['invalid']) for r in rows if r['stratum'] == s]) for s in ('5/5', '4/5', '3/5', '<=2/5')}
out['wrong_majority_among_valid_by_stratum'] = {
    s: ci([float(r['wrong']) for r in rows if r['stratum'] == s and not r['invalid']]) for s in ('5/5', '4/5', '3/5', '<=2/5')}
out['usable_label_by_stratum'] = {  # valid question AND majority judged correct
    s: ci([float(not r['invalid'] and r['correct']) for r in rows if r['stratum'] == s]) for s in ('5/5', '4/5', '3/5', '<=2/5')}
out['invalid_by_run_third'] = {f'{k}:{t}': ci([float(r['invalid']) for r in rows if r['run'] == k and r['third'] == t])
                               for k in ('q35', 'q3vl', 'q25') for t in (0, 1, 2)}
out['mean_proposer_reward'] = dict(invalid=ci([r['proposer_reward'] for r in rows if r['invalid']]),
                                   valid=ci([r['proposer_reward'] for r in rows if not r['invalid']]))
print(json.dumps(out, indent=1))
