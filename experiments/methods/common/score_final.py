#!/usr/bin/env python3
"""Score answer sets with the 16k re-run merged in and the final-answer rule (user decisions, 16-17 Nov 2026).

  python3 score_final.py PANEL NAME=ORIG_DIR[:LONG_DIR] [...] [--raw] [--results FILE]

ORIG_DIR holds an endpoint's original eval_peft.py answers (shard_*.jsonl, all 27,816 requests; last record per request
counts, as in the scorers). LONG_DIR holds its 16k re-run answers (eval_peft.py --redo_cutoff): every original answer
cut off at its cap (finished = false) must have one; it replaces the original. An answer still unfinished at 16,384 new
tokens counts as wrong (user rule, 16 Nov): its text is set to "" and every scorer marks "" wrong (MMMU's official
parser would guess at random on "", so an empty reply is made an empty parse - the only change to the scorers).

Final-answer rule (user chose "all answers, all models", 17 Nov; fixed before any re-run answer was scored): each
answer's final segment = the text after the later of the last \\boxed{...} and the last answer marker (final answer /
correct answer|option|choice / the answer is / answer: / 答案), else its last non-empty line; markdown ** $ ✅ removed,
whitespace collapsed. The segment is scored when the benchmark's unchanged parser finds an answer in it (MMMU: the
parse does not change with the random seed); otherwise the full text is scored, as before. Hand check (random 60
finished long answers, no answer keys): 60/60 read the answer the model states; the plain scorers misread 26/60.

The scorers themselves are unchanged: score_quick_bench.py (POPE, HallusionBench, MMBench, MathVista),
score_panel_c.py (RealWorldQA, CV-Bench, MMStar, ChartQA, AI2D), score_three.py (MMMU, A-OKVQA). PANEL/outputs/<NAME>/
gets the texts actually scored, with provenance per answer (source orig|16k, used segment|full|forced_wrong).
--raw: no merge, no rule (regression check: must equal results/shared_evaluator_scores.json).
--rule-only: no merge; the rule on the original answers (cut-off ones read as written, as before).
--rerun-only: 16k merge (unfinished = wrong) read with the plain scorers. Both print only (split of the change).
--judged JROOT: cross-check with the local judge's extracted answers (judge_extract.py v3 outputs JROOT/<NAME>/; user,
17 Nov). Per endpoint, stored under 'judge' next to the main row (never replacing it): B = judge answers, unfinished at
16,384 = wrong; C = judge answers for every response (truncated ones recovered when the judge finds a stated answer);
per-answer agreement of rule and judge credit on finished answers; finished-only accuracy and unfinished count per
benchmark. --partial (with --judged): agreement on the judged subset only, no scores (GPU test).
Number words (user, 17 Nov, fixed before re-scoring, all models): on MathVista integer/float questions an answer that
is only a number word (zero ... twenty, optional final period) is read as its digit (the digits-only scorer marked
"zero" / "six" wrong; found by the judge cross-check: Qwen3-VL family 6-11 per model, Qwen3.5 none). Results are merged into
--results (default results/final_answer_scores.json), never into the frozen files.
"""
import argparse, importlib.util, json, re, subprocess, sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
QB = PROJECT / 'runs/quick_bench_20260924_001'
sys.path.insert(0, str(PROJECT))
REQUESTS = 27816
ELEVEN = ('mmmu', 'aokvqa', 'realworldqa', 'cvbench', 'mmstar', 'chartqa', 'ai2d', 'pope_acc', 'hallusionbench_aacc',
          'mmbench_circular', 'mathvista')

MARKERS = re.compile(r'final answer|correct answer|correct option|correct choice|the answer is|answer\s*[:：]|答案', re.I)
SEP = r'(?:[\s:：>]|[-—](?![\d.]))*'  # separators; a dash before a digit is a minus sign and is kept


NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen '
    'eighteen nineteen twenty'.split())}


def number_word(parsers, d, rid, t):
    """MathVista integer/float answer that is only a number word -> its digit (else unchanged)."""
    if d != 'mathvista' or parsers is None:
        return t
    ref = parsers.q.REFS[rid]
    if ref['question_type'] == 'multi_choice' or ref['answer_type'] not in ('integer', 'float'):
        return t
    w = t.strip().rstrip('.').strip().lower()
    return NUMBER_WORDS.get(w, t)


def _clean(s, after_marker=False):
    s = re.sub(r'\s+', ' ', s.replace('**', '').replace('✅', '').replace('$', '')).strip()
    lead = SEP + (r'(?:is\b|是|为)?' + SEP if after_marker else '')
    return re.sub('^' + lead, '', s, flags=re.I).strip()


def _boxed(t, i):
    j = k = i + 7; depth = 1
    while k < len(t) and depth:
        depth += {'{': 1, '}': -1}.get(t[k], 0); k += 1
    return t[j:k - 1] if depth == 0 else t[j:]


def segment(t):
    """Final-answer segment of a reply (see module docstring)."""
    b = t.rfind('\\boxed{'); m = None
    for m in MARKERS.finditer(t):
        pass
    if m and m.start() > b and _clean(t[m.end():], True):
        return _clean(t[m.end():], True)
    if b >= 0 and _clean(_boxed(t, b)):
        return _clean(_boxed(t, b))
    if m and _clean(t[m.end():], True):
        return _clean(t[m.end():], True)
    lines = [l for l in t.splitlines() if _clean(l)]
    return _clean(lines[-1]) if lines else ''


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


class Parsers:
    """Does the benchmark's own parser find an answer in a text? (Reads only answer formats and option counts.)"""
    def __init__(self):
        self.q = _load('sqb_final', QB / 'score_quick_bench.py')
        self.c = _load('spc_final', QB / 'score_panel_c.py')
        self.c_refs, self.meta = self.c.references()
        self.st, self.sb, self.codes, self.mmref = _mmmu()

    def found(self, d, rid, t):
        q = self.q
        if not t.strip():
            return False
        if d in ('pope', 'hallusionbench'):
            return q.yes_no(t) != ''
        if d == 'mmbench':
            return bool(q.EXTRACT(t, choices=q.REFS[rid]['choices']))
        if d == 'mathvista':
            ref = q.REFS[rid]
            if ref['question_type'] == 'multi_choice':
                return bool(q.EXTRACT(t, choices=list('ABCDEFGHIJ'[:len(ref['choices'])])))
            if ref['answer_type'] in ('integer', 'float'):
                return q.number(t) is not None
            if ref['answer_type'] == 'list':
                return bool(re.search(r'\[.*?\]', t, re.S))
            return True
        if d in ('ai2d', 'cvbench', 'mmstar', 'realworldqa'):
            choices = [chr(65 + i) for i in range(len(self.meta[rid].get('choices', ['A', 'B', 'C', 'D'])))]
            gold = self.c_refs[d][rid]
            mc = d != 'realworldqa' or gold.strip().upper() in choices  # the scorer's own MC / free-form split
            return bool(q.EXTRACT(t.strip(), choices=choices)) if mc else True
        if d == 'mmmu':
            ref = self.mmref[rid]
            if ref['question_type'] != 'multiple-choice':
                return bool(self._ns(42)['parse_open_response'](t))
            ch = [chr(65 + j) for j in range(len(ref['options']))]; opts = dict(zip(ch, ref['options']))
            picks = {self._ns(s)['parse_multi_choice_response'](t, ch, opts) for s in (42, 1, 2, 3, 4, 5)}
            return len(picks) == 1  # a parse that changes with the seed is a random guess
        return True  # chartqa, aokvqa: the scorer compares the text itself

    def _ns(self, seed):
        return self.sb.evaluator_namespace(self.codes['mmmu'], self.sb.ParserRandom(seed))


def _mmmu():
    """score_three.py's MMMU references and official parser, read from the read-only /mnt/oldssd mount (as
    score_three_oldssd.py); the scorer's hash checks still apply."""
    EVAL = PROJECT / 'runs/natural_conjunction_scale_20260922_001/evaluation'
    sys.path.insert(0, str(EVAL))
    import panel, operations  # noqa: E401
    old, new = '/ssd1/', '/mnt/oldssd/'
    use_oldssd = (not Path('/ssd1/ICLR_project_natural_conjunction_20260920_001').exists()
                  and Path('/mnt/oldssd/ICLR_project_natural_conjunction_20260920_001').exists())
    if use_oldssd:
        panel.PUBLIC = Path(str(panel.PUBLIC).replace(old, new)); operations.B2 = panel.PUBLIC
        operations.PROCESSOR = operations.PROCESSOR.replace(old, new)
    st = _load('score_three_final', QB / 'score_three.py')
    if use_oldssd:
        for capsule in st.PLAN['capsules'].values():
            capsule['path'] = capsule['path'].replace(old, new)
    sb = st.sb; codes = sb.load_official_sources(st.ADAPTER.OFFICIAL)
    rows = sorted([x for x in st.PUBLIC if x['dataset'] == 'mmmu'], key=lambda r: r['request_id'])
    rr = sb._reference_rows('mmmu', st.references()['mmmu'], rows)
    # An empty reply is an empty parse (not a random guess): answers unfinished at 16k are wrong (user rule).
    if not getattr(sb, '_final_empty_patch', False):
        base = sb.evaluator_namespace
        def namespace(code, *rest):
            ns = base(code, *rest)
            if 'parse_multi_choice_response' in ns:
                mc, op = ns['parse_multi_choice_response'], ns['parse_open_response']
                ns['parse_multi_choice_response'] = lambda r, ch, ix: '' if not str(r).strip() else mc(r, ch, ix)
                ns['parse_open_response'] = lambda r: [] if not str(r).strip() else op(r)
            return ns
        sb.evaluator_namespace = namespace; sb._final_empty_patch = True
    return st, sb, codes, {row['request_id']: ref for row, ref in zip(rows, rr)}


def last_records(d):
    last = {}
    for f in sorted(Path(d).glob('shard_*.jsonl')):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            last[r['request_id']] = r
    return last


class Credits:
    """Per-answer credit (0..1) under the headline scorers' own rules, for any subset of answers (rule-judge agreement,
    finished-only accuracy). MMBench: per row (CircularEval needs all copies); MMMU: official parser (an answer with no
    parse gets the scorer's random pick, which can differ from the full-order run); A-OKVQA: literal credit."""
    def __init__(self, parsers):
        self.p = parsers; self.ext = parsers.c.x.load_deterministic_extractor(parsers.c.EVAL); self.st_refs = None

    def __call__(self, items):  # {request_id: (dataset, text)} -> {request_id: credit}
        p, q, out, by = self.p, self.p.q, {}, defaultdict(dict)
        for rid, (d, t) in items.items():
            by[d][rid] = t
        for d, tx in by.items():
            if d in ('pope', 'hallusionbench'):
                out.update({k: float(q.yes_no(t) == q.REFS[k]['answer']) for k, t in tx.items()})
            elif d == 'mmbench':
                out.update({k: float((q.EXTRACT(t or '', choices=q.REFS[k]['choices']) or '') == q.REFS[k]['answer'])
                            for k, t in tx.items()})
            elif d == 'mathvista':
                out.update({k: float(q.mathvista_correct(t, q.REFS[k])[0]) for k, t in tx.items()})
            elif d in p.c.x.NEW:
                full = {k: '' for k, m in p.meta.items() if m['dataset'] == d}; full.update(tx)
                for r in p.c.x.score_rows(d, full, p.c_refs[d], p.meta, mcq_extractor=self.ext)['rows']:
                    if r['request_id'] in tx:
                        out[r['request_id']] = r['score'] if d == 'chartqa' else r['flexible_score']
            elif d in ('mmmu', 'aokvqa'):
                st = p.st; self.st_refs = self.st_refs or st.references()
                rows = sorted([x for x in st.PUBLIC if x['dataset'] == d], key=lambda r: r['request_id'])
                full = {r['request_id']: tx.get(r['request_id'], '') for r in rows}
                credits = st.score({d: {'e': full}, **{o: {} for o in ('mmmu', 'aokvqa', 'textvqa') if o != d}},
                                   self.st_refs)[d]['e'][1]
                out.update({r['request_id']: c for r, c in zip(rows, credits) if r['request_id'] in tx})
        return out


def build(name, orig, long, raw, parsers, panel, merge=True, rule=True, judge=None, recover=False):
    o = last_records(orig)
    assert len(o) == REQUESTS, (name, 'original answers', len(o))
    cut = {k for k, r in o.items() if not r['finished']}
    merge = merge and not raw; rule = rule and not raw
    L = last_records(long) if long and merge else {}
    if long and merge:
        assert set(L) <= cut, (name, 're-run answers outside the cut-off set')
        missing = cut - set(L)
        assert not missing, (name, f'{len(missing)} cut-off answers lack a 16k answer')
        bad = [k for k in L if not L[k]['text'].startswith(o[k]['text'][:-1] if o[k]['text'] else '')]
        assert not bad, (name, f'{len(bad)} re-run answers do not continue the cut-off text')
    stats = dict(requests=REQUESTS, cut_at_original_cap=len(cut), rerun=len(L), segment=0, full=0, forced_wrong=0, judge=0, number_word=0)
    out = panel / 'outputs' / name; out.mkdir(parents=True, exist_ok=True)
    with (out / 'shard_00_of_01.jsonl').open('w') as w:
        for k in sorted(o):
            r = L.get(k, o[k]); src = '16k' if k in L else 'orig'; text = r['text']
            if judge is not None:  # the judge's answer is read with the same rule (it may copy "\boxed{C}" or "(C) 22.6 cm")
                text, used = (judge[k]['text'], 'judge') if r['finished'] or recover else ('', 'forced_wrong')
                seg = segment(text) if text else ''
                text = seg if seg and parsers.found(r['dataset'], k, seg) else text
                text = number_word(parsers, r['dataset'], k, text)
            elif merge and not r['finished']:
                text, used = '', 'forced_wrong'
            elif not rule:
                used = 'full'
            else:
                seg = segment(text)
                used = 'segment' if seg and parsers.found(r['dataset'], k, seg) else 'full'
                text = seg if used == 'segment' else text
                nw = number_word(parsers, r['dataset'], k, text)
                if nw != text:
                    stats['number_word'] += 1; text = nw
            stats[used] += 1
            w.write(json.dumps(dict(request_id=k, dataset=r['dataset'], endpoint=name, text=text, source=src, used=used,
                                    finished=r['finished'], n_tokens=r['n_tokens'])) + '\n')
    return {k: v for k, v in stats.items() if v or k not in ('judge', 'number_word')}


def judged(a, parsers):
    """Judge cross-check (see module docstring). Returns {endpoint: judge block}."""
    cred = Credits(parsers); blocks = {}
    for spec in a.endpoints:
        name, _, dirs = spec.partition('='); orig, _, long = dirs.partition(':')
        J = last_records(Path(a.judged) / name)
        rp = a.panel / 'rule'; build(name, orig, long or None, False, parsers, rp)
        R = {r['request_id']: r for r in map(json.loads, (rp / 'outputs' / name / 'shard_00_of_01.jsonl').read_text().splitlines())}
        if not a.partial:
            assert set(J) == set(R), (name, f'judge covers {len(set(J) & set(R))} of {len(R)} answers')
        ks = sorted(set(J) & set(R))
        jt = {}
        for k in ks:  # same reading of the judge's answer as in build()
            seg = segment(J[k]['text']) if J[k]['text'] else ''
            jt[k] = number_word(parsers, R[k]['dataset'], k, seg if seg and parsers.found(R[k]['dataset'], k, seg) else J[k]['text'])
        cr = cred({k: (R[k]['dataset'], R[k]['text']) for k in ks}); cj = cred({k: (R[k]['dataset'], jt[k]) for k in ks})
        per = defaultdict(lambda: dict(n=0, finished=0, agree=0, rule_correct=0, unfinished=0, recovered=0, recovered_correct=0))
        dis = []
        for k in ks:
            d = R[k]['dataset']; b = per[d]; b['n'] += 1
            if R[k]['finished']:
                b['finished'] += 1; b['agree'] += cr[k] == cj[k]; b['rule_correct'] += cr[k]
                if cr[k] != cj[k]:
                    dis.append(dict(request_id=k, dataset=d, rule_text=R[k]['text'][-300:], judge=J[k]['judge_raw'], rule_credit=cr[k], judge_credit=cj[k]))
            else:
                b['unfinished'] += 1; b['recovered'] += bool(J[k]['text']); b['recovered_correct'] += cj[k]
        tot = {key: sum(b[key] for b in per.values()) for key in ('n', 'finished', 'agree', 'unfinished', 'recovered', 'recovered_correct')}
        block = dict(judged=len(ks), agreement_finished=round(100 * tot['agree'] / max(1, tot['finished']), 2), totals=tot,
                     per_benchmark={d: dict(b, agreement=round(100 * b['agree'] / max(1, b['finished']), 2),
                                            finished_only_accuracy=round(100 * b['rule_correct'] / max(1, b['finished']), 2))
                                    for d, b in sorted(per.items())})
        (a.panel / f'disagreements_{name}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in dis))
        if not a.partial:
            for tag, rec in (('B_unfinished_wrong', False), ('C_recovered', True)):
                build(name, orig, long or None, False, parsers, a.panel / tag, judge=J, recover=rec)
        blocks[name] = block
    if not a.partial:
        for tag in ('B_unfinished_wrong', 'C_recovered'):
            for ep, row in score(a.panel / tag).items():
                blocks[ep][tag] = row
    return blocks


def score(panel):
    for script in ('score_quick_bench.py', 'score_panel_c.py'):
        done = subprocess.run([sys.executable, str(QB / script), str(panel)], cwd=PROJECT, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f'{script} failed:\n{done.stderr[-2000:]}')
    st = _mmmu()[0]  # in-process: the empty-reply patch must be active
    st.main(str(panel))
    quick = json.loads((panel / 'scores.json').read_text()); c = json.loads((panel / 'panel_c_scores.json').read_text())
    three = json.loads((panel / 'three_scores.json').read_text()); out = {}
    for ep in sorted(quick):
        s = quick[ep]['scores']
        row = dict(mmmu=three['mmmu'][ep], aokvqa=three['aokvqa'][ep], realworldqa=c[ep]['realworldqa']['score'],
                   cvbench=c[ep]['cvbench']['score'], mmstar=c[ep]['mmstar']['score'], chartqa=c[ep]['chartqa']['score'],
                   ai2d=c[ep]['ai2d']['score'], pope_acc=s['pope']['accuracy'], hallusionbench_aacc=s['hallusionbench']['aAcc'],
                   mmbench_circular=s['mmbench']['circular'], mathvista=s['mathvista']['accuracy'])
        row = {k: round(v, 2) for k, v in row.items()}
        row['average_11'] = round(sum(row[k] for k in ELEVEN) / len(ELEVEN), 2)
        out[ep] = row
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('panel', type=Path); p.add_argument('endpoints', nargs='+')
    p.add_argument('--raw', action='store_true'); p.add_argument('--rule-only', action='store_true')
    p.add_argument('--rerun-only', action='store_true'); p.add_argument('--judged'); p.add_argument('--partial', action='store_true')
    p.add_argument('--results', type=Path, default=PROJECT / 'results/final_answer_scores.json'); a = p.parse_args()
    assert not (a.panel / 'outputs').exists(), f'{a.panel}/outputs exists: use a fresh panel'
    parsers = None if (a.raw or a.rerun_only) and not a.judged else Parsers()
    if a.judged:
        blocks = judged(a, parsers)
        print(json.dumps({ep: {k: v for k, v in b.items() if k != 'per_benchmark'} for ep, b in blocks.items()}, indent=1))
        for ep, b in blocks.items():
            print(ep); [print(f'  {d:15s}', v) for d, v in b['per_benchmark'].items()]
        if not a.partial:
            results = json.loads(a.results.read_text())
            for ep, b in blocks.items():
                assert ep in results['scores'], f'{ep}: score the main row first'
                results['scores'][ep]['judge'] = b
            a.results.write_text(json.dumps(results, indent=1) + '\n')
        return
    stats = {}
    for spec in a.endpoints:
        name, _, dirs = spec.partition('='); orig, _, long = dirs.partition(':')
        stats[name] = build(name, orig, long or None, a.raw, parsers, a.panel, merge=not a.rule_only, rule=not a.rerun_only)
        print(name, stats[name], flush=True)
    rows = score(a.panel)
    if a.raw or a.rule_only or a.rerun_only:
        print(json.dumps(rows, indent=1)); return
    results = json.loads(a.results.read_text()) if a.results.exists() else dict(
        note='16k re-run merged (unfinished at 16,384 = wrong) + final-answer rule; experiments/methods/common/score_final.py',
        scores={})
    for ep, r in rows.items():
        results['scores'][ep] = dict(r, counts=stats[ep], sources=dict(zip(('orig', 'long'), next(
            s.partition('=')[2].split(':') + [None] for s in a.endpoints if s.partition('=')[0] == ep)[:2])))
    a.results.write_text(json.dumps(results, indent=1) + '\n')
    print(f"{'endpoint':28s}" + ''.join(f'{k[:8]:>9s}' for k in ELEVEN) + f"{'avg11':>8s}")
    for ep, r in rows.items():
        print(f'{ep:28s}' + ''.join(f'{r[k]:9.2f}' for k in ELEVEN) + f"{r['average_11']:8.2f}")


if __name__ == '__main__':
    main()
