#!/usr/bin/env python3
"""Agreement of batched generation (eval_peft.py --batch) with one-at-a-time answers (26 Nov 2026; rule fixed in
experiments/methods/ours/learnability/README.md before any result): per-answer credit agreement >= 99.5% AND accuracy
difference <= 0.5 points on the same requests. Both sides are read with score_final's final-answer rule; answers still
unfinished count as wrong, as in score_final.

  python3 batch_agreement.py NEW_DIR REF_DIR [--out FILE]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_final as sf  # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument('new'); p.add_argument('ref'); p.add_argument('--out', type=Path)
    a = p.parse_args()
    N, R = sf.last_records(a.new), sf.last_records(a.ref)
    ks = sorted(N); assert ks and set(ks) <= set(R), 'new answers must be a subset of the reference'
    parsers = sf.Parsers(); cred = sf.Credits(parsers)

    def read(r):  # score_final's reading of one answer
        if not r['finished']:
            return ''
        seg = sf.segment(r['text']); t = seg if seg and parsers.found(r['dataset'], r['request_id'], seg) else r['text']
        return sf.number_word(parsers, r['dataset'], r['request_id'], t)
    cn = cred({k: (N[k]['dataset'], read(N[k])) for k in ks}); cr = cred({k: (R[k]['dataset'], read(R[k])) for k in ks})
    n = len(ks); agree = sum(cn[k] == cr[k] for k in ks)
    out = dict(n=n, exact_text=sum(N[k]['text'] == R[k]['text'] for k in ks), finished_same=sum(N[k]['finished'] == R[k]['finished'] for k in ks),
               credit_agree=agree, credit_agree_pct=round(100 * agree / n, 2),
               acc_new=round(100 * sum(cn.values()) / n, 2), acc_ref=round(100 * sum(cr.values()) / n, 2),
               new_only_right=sum(cn[k] > cr[k] for k in ks), ref_only_right=sum(cr[k] > cn[k] for k in ks))
    out['acc_diff'] = round(out['acc_new'] - out['acc_ref'], 2)
    out['PASS'] = out['credit_agree_pct'] >= 99.5 and abs(out['acc_diff']) <= 0.5
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
