#!/usr/bin/env python3
"""The question grammar the generating Proposer writes in, and the program that verifies its questions.

The Proposer sees only the image and PROPOSER_PROMPT (formats and the object vocabulary). It never sees detector,
depth, OCR or chart output. It writes one line; `verify(line, facts, vocab)` then decides, from frozen-component
facts that only the program reads, whether the line is a question with a supported answer set:

  exists | OBJECT                          Is there a OBJECT in the image? (yes/no)
  count | OBJECT                           How many OBJECT are in the image? (1-4)
  closer | OBJECT | OBJECT                 Which is closer to the camera?
  relation | OBJECT | RELATION | OBJECT    Is the OBJECT RELATION the OBJECT? (left of / right of / above / below; yes/no)
  text | DIRECTION | WORDS                 What text is written directly DIRECTION the text "WORDS"?
  chart max | COLUMN / chart min | COLUMN  Which label has the highest / lowest value of COLUMN?
  chart greater | COLUMN | LABEL | LABEL   Is the value of COLUMN for LABEL greater than for LABEL? (yes/no)

Multi-step types (only when a run declares multi=True; several table values combined, answered with a larger budget):
  chart diff | COLUMN | LABEL | LABEL      What is the difference between the values of COLUMN for LABEL and LABEL?
  chart range | COLUMN                     What is the difference between the highest and the lowest value of COLUMN?
Harder chart types (only when a run declares multi=2; chosen 15 Oct 2026 by the hardness probe, runs/hardness_probe_20261015,
where the untouched Solver answered them right 51-64% of the time, against ~95% for the types above):
  chart mean | COLUMN                      What is the average value of COLUMN over all labels? (3-10 labels)
  chart second | COLUMN                    Which label has the second highest value of COLUMN?
  chart above | COLUMN | LABEL             How many labels have a value of COLUMN greater than that of LABEL?
  chart gap | LABEL | SERIES | SERIES      What is the difference between the values of SERIES and SERIES for LABEL? (multi-series)
(Chained photo questions were measured on 3,000 bank images and dropped: certified counts are almost always 1, so a
count difference was valid on 12% of photos and answered "0" in 92% of those; "how many X left of Y" was valid on 7%.)

Verdicts: 'valid' (question + answers), 'malformed' (not a grammar line, unknown object or wrong field count),
'unsupported' (well formed, but the evidence does not decide it, or the family does not apply to this image).
Support rules are the audited rules of src/component_questions.py (absence: RT-DETRv2 >= .85 present, or no
RT-DETRv2 box and OWLv2 max < .05; count: two detectors agree; depth: ratio 1.25, no box overlap, OWLv2 counts
agree; OCR: unique anchor line; chart: single-series table, strict max/min/compare). New here: `relation`, which
needs exactly one instance of each object (both detectors) and a strict separation in that direction. The multi-step
chart types use the same single-series table and need two distinct values; `chart gap` needs a table of 2-5 series.

The Solver may also practise on verified questions with its own sampled answers (solver_question, solver_correct):
the question is shown with the usual short-answer instruction, and an answer is correct when its final answer states
the supported one (multiple choice: the letter; counts: the number; chart differences: within 5%).
"""
import json
import re
from collections import Counter

from . import natural_evidence as ev
from .component_questions import YESNO, _overlap, parse_table

ABSENT_MAX, OWL_COUNT_SCORE, DEPTH_RATIO, MARGIN = .05, .3, 1.25, .01
DIRECTIONS = ('above', 'below', 'left of', 'right of')
PROPOSER_PROMPT = (
    'You write one training question about this image for a student model. Look at the image and write exactly one '
    'line in one of these formats (use | between fields, nothing else):\n'
    'exists | OBJECT\ncount | OBJECT\ncloser | OBJECT | OBJECT\nrelation | OBJECT | left of / right of / above / below | OBJECT\n'
    'text | above / below / left of / right of | WORDS WRITTEN IN THE IMAGE\nchart max | COLUMN NAME\nchart min | COLUMN NAME\n'
    'chart greater | COLUMN NAME | LABEL | LABEL\n'
    'OBJECT must be one of: {objects}.\n'
    'Choose a question that is answerable from this image and that would teach the student something it may get wrong.')


FAMILY_FORMATS = {'exists': 'exists | OBJECT', 'count': 'count | OBJECT', 'closer': 'closer | OBJECT | OBJECT',
                  'relation': 'relation | OBJECT | left of / right of / above / below | OBJECT',
                  'text': 'text | above / below / left of / right of | WORDS WRITTEN IN THE IMAGE', 'chart max': 'chart max | COLUMN NAME',
                  'chart min': 'chart min | COLUMN NAME', 'chart greater': 'chart greater | COLUMN NAME | LABEL | LABEL'}
MULTI_FORMATS = {'chart diff': 'chart diff | COLUMN NAME | LABEL | LABEL', 'chart range': 'chart range | COLUMN NAME'}
HARD_FORMATS = {'chart mean': 'chart mean | COLUMN NAME', 'chart second': 'chart second | COLUMN NAME',
                'chart above': 'chart above | COLUMN NAME | LABEL', 'chart gap': 'chart gap | LABEL | SERIES NAME | SERIES NAME'}
MULTI_STEP = ('chart_diff',)  # task family of the multi-step (numeric) types
# Question types that can apply to each kind of teaching image (the kind is the image's source pool: COCO photographs,
# TextVQA-train scene text, ChartQA-train charts), used when the run assigns a type to each written line.
KIND_FAMILIES = dict(photo=('exists', 'count', 'closer', 'relation'), text=('text',), chart=('chart max', 'chart min', 'chart greater'),
                     clean=('exists',), paste=('count',))
# Clean kinds (9 Nov 2026; the rules of experiments/methods/ours/clean_check.py, which passed R1-R5 on 8 Nov): the bank stores, per
# image, the classes CONFIRMED present / absent (RT-DETRv2 + OWLv2 + LLMDet votes, ambiguous COCO names excluded) and, for a
# composite with pasted copies of one class, that class's verified count (1-7). verify only looks the line up in these sets:
#   clean  a training photo: exists | OBJECT -> yes (confirmed present) / no (confirmed absent); anything else unsupported
#   paste  a composite: count | PASTED CLASS -> its count (the only type assigned on composites; the bank leaves 'absent'
#          empty there, since a cutout may carry other objects, so exists is answered only for the pasted class: yes)
CLEAN_COUNTS = tuple(str(n) for n in range(1, 10))
# Writing hints of the clean kinds (amendment 9 Nov 2026, before any pilot result: in the smoke test nearly every exists line
# named a visible object, so 'no' questions on the Solver's own hallucinations, the hard case of the clean check, were rare).
CLEAN_HINTS = dict(clean=dict(exists='\nThe object may be in the image or not: a good question names an object the student might '
                                     'wrongly think it sees, or might miss.'),
                   paste=dict(count='\nA good question counts an object that appears several times, which the student might miscount.'))
MULTI_KIND_FAMILIES = dict(KIND_FAMILIES, chart=KIND_FAMILIES['chart'] + tuple(MULTI_FORMATS))
HARD_KIND_FAMILIES = dict(KIND_FAMILIES, chart=MULTI_KIND_FAMILIES['chart'] + tuple(HARD_FORMATS))
# Open questions (only when a run declares open_questions; v7, 15 Oct 2026): the writer may also ask a question in its own
# words. No program can verify it, so it is checked only for form (verify_open); its pseudo-answer is the strict majority
# of the Solver's own sampled answers (consensus), as in EvoLMM, while every grammar question keeps its verified answer.
OPEN_FORMAT = 'ask | YOUR QUESTION'
OPEN_LINE = ('ask | YOUR QUESTION   (a question in your own words that needs careful looking or a short reasoning step about '
             'this image and has one short answer: a number, a word or a short phrase; not a yes/no question; do not give the answer)')
OPEN_SUFFIX = '\nThink briefly, then give the final answer (a number, a word or a short phrase) on the last line in the form "Answer: <answer>".'
OPEN_WORDS = (4, 40)
_YESNO_START = {'is', 'are', 'am', 'was', 'were', 'do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'shall', 'has',
                'have', 'had', 'may', 'might', 'must'}


def kind_families(multi=False):
    """multi: False (base grammar), True / 1 (+ multi-step types), 2 (+ multi-step and harder chart types)."""
    return HARD_KIND_FAMILIES if multi >= 2 else MULTI_KIND_FAMILIES if multi else KIND_FAMILIES


def prompt(vocab, family=None, multi=False, opened=False, kind=None):
    """opened: the open 'ask' format is listed too (open_questions runs). kind: the image kind (only the clean kinds add a hint)."""
    text = PROPOSER_PROMPT.format(objects=', '.join(vocab))
    extra = dict(MULTI_FORMATS, **(HARD_FORMATS if multi >= 2 else {})) if multi else {}
    if multi:
        last = FAMILY_FORMATS['chart greater'] + '\n'
        text = text.replace(last, last + ''.join(f + '\n' for f in extra.values()))
    formats = dict(FAMILY_FORMATS, **extra)
    if opened:
        text = text.replace('\nOBJECT must be one of', '\n' + OPEN_LINE + '\nOBJECT must be one of'); formats['ask'] = OPEN_FORMAT
    if family is None:
        return text
    return text + f'\nThis time, write the question in the "{family}" format: {formats[family]}' + CLEAN_HINTS.get(kind, {}).get(family, '')


def head(spec):
    """The grammar format a parsed line used (the type a line was asked to have is compared with this)."""
    return 'chart ' + spec['op'] if spec['family'] == 'chart' else spec['family']


def _norm(text):
    return ' '.join(str(text).casefold().replace('"', ' ').split())


def parse(line, vocab, multi=False):
    """Grammar line -> spec dict, or None. Only the first non-empty line counts. multi: also the multi-step types."""
    text = next((l for l in str(line).splitlines() if l.strip()), '')
    fields = [f.strip() for f in text.strip().strip('`').split('|')]
    if not fields or not fields[0]:
        return None
    head = _norm(fields[0]); args = fields[1:]; objects = {_norm(c): c for c in vocab}
    obj = lambda x: objects.get(_norm(x))
    if head in ('exists', 'count') and len(args) == 1 and obj(args[0]):
        return dict(family=head, object=obj(args[0]))
    if head == 'closer' and len(args) == 2 and obj(args[0]) and obj(args[1]) and obj(args[0]) != obj(args[1]):
        a, b = sorted((obj(args[0]), obj(args[1])))  # the same question either way round
        return dict(family='closer', a=a, b=b)
    if head == 'relation' and len(args) == 3 and obj(args[0]) and obj(args[2]) and _norm(args[1]) in DIRECTIONS and obj(args[0]) != obj(args[2]):
        return dict(family='relation', a=obj(args[0]), relation=_norm(args[1]), b=obj(args[2]))
    if head == 'text' and len(args) == 2 and _norm(args[0]) in DIRECTIONS and _norm(args[1]):
        return dict(family='text', direction=_norm(args[0]), anchor=' '.join(args[1].split()))
    if head in ('chart max', 'chart min') and len(args) == 1 and _norm(args[0]):
        return dict(family='chart', op=head.split()[1], column=args[0].strip())
    if head == 'chart greater' and len(args) == 3 and all(_norm(a) for a in args) and _norm(args[1]) != _norm(args[2]):
        return dict(family='chart', op='greater', column=args[0].strip(), x=args[1].strip(), y=args[2].strip())
    if not multi:
        return None
    if head == 'chart diff' and len(args) == 3 and all(_norm(a) for a in args) and _norm(args[1]) != _norm(args[2]):
        x, y = sorted((args[1].strip(), args[2].strip()), key=_norm)  # the difference is symmetric
        return dict(family='chart', op='diff', column=args[0].strip(), x=x, y=y)
    if head == 'chart range' and len(args) == 1 and _norm(args[0]):
        return dict(family='chart', op='range', column=args[0].strip())
    if multi < 2:
        return None
    if head in ('chart mean', 'chart second') and len(args) == 1 and _norm(args[0]):
        return dict(family='chart', op=head.split()[1], column=args[0].strip())
    if head == 'chart above' and len(args) == 2 and all(_norm(a) for a in args):
        return dict(family='chart', op='above', column=args[0].strip(), x=args[1].strip())
    if head == 'chart gap' and len(args) == 3 and all(_norm(a) for a in args) and _norm(args[1]) != _norm(args[2]):
        a, b = sorted((args[1].strip(), args[2].strip()), key=_norm)  # the difference is symmetric
        return dict(family='chart', op='gap', label=args[0].strip(), a=a, b=b)
    return None


def key(spec):
    return 'gen-v1:' + json.dumps(spec, sort_keys=True, ensure_ascii=False)


def _task(spec, family, question, answers, vocabulary):
    return dict(task_id=key(spec), query_key=key(spec), family=family, question=question, answers=sorted(set(answers)),
                admitted_answers=sorted(set(answers)), answer_vocabulary=vocabulary, spec=spec)


def _photo(spec, f, vocab):
    det = f['detections']; n_det = Counter(d['label'] for d in det); owl_n = Counter(f['owl_counts'])
    fam = spec['family']
    if fam == 'exists':
        c = spec['object']; q = f'Is there a {c} in the image? Answer yes or no.'
        if n_det[c]:
            return _task(spec, 'absence', q, ['yes'], YESNO)
        if f['owl_max'].get(c, 1.) < ABSENT_MAX:
            return _task(spec, 'absence', q, ['no'], YESNO)
        return None
    if fam == 'count':
        c = spec['object']
        if not n_det[c]:
            return None
        support = ev.count_certificates(ev.CountQuery(c), det, vocab, threshold=.85, margin=MARGIN, max_detections=300)
        if support and int(next(iter(support))) == owl_n[c]:
            return _task(spec, 'count', f'How many {c} are in the image? Answer with a number.', [next(iter(support))], list(ev.COUNT_ANSWERS))
        return None
    if fam == 'closer':
        a, b = spec['a'], spec['b']
        known = {d['label'] for d in det if not f['nearness'].get(d['id'], 0) > 0}
        facts = [d for d in det if d['label'] not in known]
        if not n_det[a] or not n_det[b] or {a, b} & known or owl_n[a] != n_det[a] or owl_n[b] != n_det[b]:
            return None
        if any(_overlap(x['box'], y['box']) for x in facts if x['label'] == a for y in facts if y['label'] == b):
            return None
        query = ev.DepthQuery(*sorted((a, b)))
        support = ev.depth_certificates(query, facts, f['nearness'], vocab, threshold=.85, margin=MARGIN, max_detections=300, depth_ratio=DEPTH_RATIO)
        return _task(spec, 'depth', ev.depth_question(query, vocab), list(support), [a, b]) if support else None
    if fam == 'relation':
        a, b, r = spec['a'], spec['b'], spec['relation']
        if not (n_det[a] == n_det[b] == owl_n[a] == owl_n[b] == 1):
            return None
        A = next(d['box'] for d in det if d['label'] == a); B = next(d['box'] for d in det if d['label'] == b)
        holds = dict(**{'left of': lambda p, q: p[2] + MARGIN < q[0], 'right of': lambda p, q: q[2] + MARGIN < p[0],
                        'above': lambda p, q: p[3] + MARGIN < q[1], 'below': lambda p, q: q[3] + MARGIN < p[1]})
        opposite = {'left of': 'right of', 'right of': 'left of', 'above': 'below', 'below': 'above'}[r]
        q = f'Is the {a} {r} the {b}? Answer yes or no.'
        if holds[r](A, B):
            return _task(spec, 'relation', q, ['yes'], YESNO)
        if holds[opposite](A, B):
            return _task(spec, 'relation', q, ['no'], YESNO)
        return None
    return None


def _clean(spec, f):
    """Clean kinds: the line is looked up in the confirmed sets written at bank time (see CLEAN_COUNTS above)."""
    c = spec['object']
    if spec['family'] == 'exists':
        q = f'Is there a {c} in the image? Answer yes or no.'
        if c in f['present']:
            return _task(spec, 'absence', q, ['yes'], YESNO)
        if c in f['absent']:
            return _task(spec, 'absence', q, ['no'], YESNO)
        return None
    k = f.get('count', {}).get(c)
    return _task(spec, 'count', f'How many {c} are in the image? Answer with a number.', [str(k)], list(CLEAN_COUNTS)) if k else None


def _text(spec, f):
    lines = [(l['text'], l['box']) for l in f['lines'] if 0 < len(l['text'].split()) <= 6]
    matches = [(t, b) for t, b in lines if _norm(t) == _norm(spec['anchor'])]
    if len(matches) != 1 or sum(_norm(t) == _norm(spec['anchor']) for t, _ in lines) != 1:
        return None
    anchor, a = matches[0]; m = MARGIN
    test = {'above': lambda b: b[3] + m < a[1] and b[0] < a[2] and a[0] < b[2], 'below': lambda b: a[3] + m < b[1] and b[0] < a[2] and a[0] < b[2],
            'left of': lambda b: b[2] + m < a[0] and b[1] < a[3] and a[1] < b[3], 'right of': lambda b: a[2] + m < b[0] and b[1] < a[3] and a[1] < b[3]}
    answers = [t for t, b in lines if t != anchor and test[spec['direction']](b)]
    name = 'to the left of' if spec['direction'] == 'left of' else 'to the right of' if spec['direction'] == 'right of' else spec['direction']
    q = f'What text is written directly {name} the text "{anchor}"? Answer with the text only.'
    return _task(spec, 'ocr_rel', q, answers, None) if answers else None


def _number_text(value):
    """A chart difference as written: an integer when whole, else at most 4 decimals without trailing zeros."""
    value = round(value, 4)
    return str(int(value)) if value == int(value) else ('%.4f' % value).rstrip('0').rstrip('.')


def _chart(spec, f):
    parsed = parse_table(f['table'])
    if spec['op'] == 'gap':  # multi-series table (2-5 series): one label row, two series columns
        if not parsed or not 3 <= len(parsed[0]) <= 6:
            return None
        header, table = parsed; series = {_norm(c): j for j, c in enumerate(header[1:])}; rows = {_norm(l): l for l in table}
        label, a, b = rows.get(_norm(spec['label'])), series.get(_norm(spec['a'])), series.get(_norm(spec['b']))
        if label is None or a is None or b is None or table[label][a] == table[label][b]:
            return None
        return _task(spec, 'chart_diff', f'In the chart, what is the difference between the values of "{header[1 + a]}" and "{header[1 + b]}" '
                     f'for "{label}"? Answer with a number.', [_number_text(abs(table[label][a] - table[label][b]))], None)
    if not parsed or len(parsed[0]) != 2 or len(parsed[1]) < 2:
        return None
    header, table = parsed
    if _norm(header[1]) != _norm(spec['column']):
        return None
    column = header[1]; values = {l: v[0] for l, v in table.items()}; labels = list(table)
    if spec['op'] == 'range':
        top, bottom = max(values.values()), min(values.values())
        return _task(spec, 'chart_diff', f'In the chart, what is the difference between the highest and the lowest value of "{column}"? '
                     'Answer with a number.', [_number_text(top - bottom)], None) if top != bottom else None
    if spec['op'] == 'diff':
        by = {_norm(l): l for l in labels}; x, y = by.get(_norm(spec['x'])), by.get(_norm(spec['y']))
        if not x or not y or values[x] == values[y]:
            return None
        return _task(spec, 'chart_diff', f'In the chart, what is the difference between the value of "{column}" for "{x}" and for "{y}"? '
                     'Answer with a number.', [_number_text(abs(values[x] - values[y]))], None)
    if spec['op'] == 'mean':
        if not 3 <= len(labels) <= 10:
            return None
        return _task(spec, 'chart_diff', f'In the chart, what is the average value of "{column}" over all labels? Answer with a number.',
                     [_number_text(sum(values.values()) / len(labels))], None)
    if spec['op'] == 'second':  # strict: highest > second > third
        ranked = sorted(labels, key=values.get, reverse=True)
        if len(ranked) < 3 or not values[ranked[0]] > values[ranked[1]] > values[ranked[2]]:
            return None
        return _task(spec, 'chart', f'In the chart, which label has the second highest value of "{column}"? Answer with the label only.',
                     [ranked[1]], labels)
    if spec['op'] == 'above':  # LABEL not the highest, and no other label ties with it
        x = {_norm(l): l for l in labels}.get(_norm(spec['x']))
        if not x or len(labels) < 3 or values[x] == max(values.values()) or sum(v == values[x] for v in values.values()) != 1:
            return None
        return _task(spec, 'chart_diff', f'In the chart, how many labels have a value of "{column}" greater than that of "{x}"? '
                     'Answer with a number.', [str(sum(v > values[x] for v in values.values()))], None)
    if spec['op'] in ('max', 'min'):
        best = (max if spec['op'] == 'max' else min)(values, key=values.get)
        if sum(v == values[best] for v in values.values()) != 1:
            return None
        word = 'highest' if spec['op'] == 'max' else 'lowest'
        return _task(spec, 'chart', f'In the chart, which label has the {word} value of "{column}"? Answer with the label only.', [best], labels)
    by = {_norm(l): l for l in labels}; x, y = by.get(_norm(spec['x'])), by.get(_norm(spec['y']))
    if not x or not y or values[x] == values[y]:
        return None
    return _task(spec, 'chart', f'In the chart, is the value of "{column}" for "{x}" greater than for "{y}"? Answer yes or no.',
                 ['yes' if values[x] > values[y] else 'no'], YESNO)


def verify(line, facts, vocab, multi=False):
    """-> (verdict, spec or None, task or None). The program, not the Proposer, reads the facts."""
    spec = parse(line, vocab, multi)
    if spec is None:
        return 'malformed', None, None
    kind = facts['kind']
    if kind in ('clean', 'paste'):
        task = _clean(spec, facts) if spec['family'] in ('exists', 'count') else None
    elif spec['family'] in ('exists', 'count', 'closer', 'relation'):
        task = _photo(spec, facts, vocab) if kind == 'photo' else None
    elif spec['family'] == 'text':
        task = _text(spec, facts) if kind == 'text' else None
    else:
        task = _chart(spec, facts) if kind == 'chart' else None
    return ('valid', spec, task) if task else ('unsupported', spec, None)


def _tokens(text):
    return _norm(text).split()


def _f1(a, b):
    a, b = Counter(_tokens(a)), Counter(_tokens(b)); common = sum((a & b).values())
    return 0. if not common else 2 * common / (sum(a.values()) + sum(b.values()))


def near_miss(spec, facts):
    """How close a well-formed but unsupported line came to a verifiable one, in [0, 1], read from the same facts as
    verify (the Proposer never sees them). 0: none of it is in the image (or the type does not apply to the image).
    exists 0 (unsupported = the detectors disagree); count .5 if the object is detected; closer / relation .25 per
    object detected + .25 per object whose detectors agree on its count (relation: exactly one instance);
    text: best word-F1 of the written words with a short OCR line; chart: .5 for the column name (+ .25 per label)."""
    fam, kind = spec['family'], facts['kind']
    if fam == 'ask':  # open questions are checked only for form
        return 0.
    if fam in ('exists', 'count', 'closer', 'relation'):
        if kind != 'photo' or fam == 'exists':
            return 0.
        n_det = Counter(d['label'] for d in facts['detections']); owl_n = Counter(facts['owl_counts'])
        if fam == 'count':
            return .5 * (n_det[spec['object']] > 0)
        agree = (lambda c: n_det[c] == owl_n[c] == 1) if fam == 'relation' else (lambda c: n_det[c] > 0 and n_det[c] == owl_n[c])
        return sum(.25 * (n_det[c] > 0) + .25 * agree(c) for c in (spec['a'], spec['b']))
    if fam == 'text':
        lines = [l['text'] for l in facts['lines'] if 0 < len(l['text'].split()) <= 6] if kind == 'text' else []
        return max([_f1(spec['anchor'], t) for t in lines], default=0.)
    parsed = parse_table(facts['table']) if kind == 'chart' else None
    if spec['op'] == 'gap':  # .25 each for the label and the two series names of a multi-series table
        if not parsed or not 3 <= len(parsed[0]) <= 6:
            return 0.
        series = {_norm(c) for c in parsed[0][1:]}
        return .25 * (_norm(spec['label']) in {_norm(l) for l in parsed[1]}) + .25 * (_norm(spec['a']) in series) + .25 * (_norm(spec['b']) in series)
    if not parsed or len(parsed[0]) != 2 or _norm(parsed[0][1]) != _norm(spec['column']):
        return 0.
    labels = {_norm(l) for l in parsed[1]}
    if spec['op'] == 'above':
        return .5 + .25 * (_norm(spec['x']) in labels)
    return .5 + (.25 * (_norm(spec['x']) in labels) + .25 * (_norm(spec['y']) in labels) if spec['op'] in ('greater', 'diff') else 0.)


FORMATS = ('open', 'mc', 'yesno')
OPPOSITE = {'above': 'below', 'below': 'above', 'left of': 'right of', 'right of': 'left of'}
_INSTRUCTION = re.compile(r'\s*Answer (with|yes)[^?]*$')


def _stem(question):
    return _INSTRUCTION.sub('', question).strip()


def _mc(task, stem, correct, wrong, rng, fmt_key):
    options = [correct] + list(wrong); rng.shuffle(options); letters = 'ABCD'[:len(options)]
    body = stem + '\nOptions:\n' + '\n'.join(f'{l}. {o}' for l, o in zip(letters, options)) + "\nAnswer with the option's letter."
    return dict(task, task_id=task['task_id'] + fmt_key, query_key=task['task_id'] + fmt_key, question=body,
                answers=[letters[options.index(correct)]], admitted_answers=[letters[options.index(correct)]],
                answer_vocabulary=list(letters), format='mc', options=options)


def _yn(task, question, answer, fmt_key):
    return dict(task, task_id=task['task_id'] + fmt_key, query_key=task['task_id'] + fmt_key, question=question,
                answers=[answer], admitted_answers=[answer], answer_vocabulary=list(YESNO), format='yesno')


def render(task, facts, fmt, rng):
    """Show one verified question as an open, multiple-choice or yes/no question. Every wrong option is provably
    wrong from the same facts that decided the answer; without one, the open form is kept. Returns a task."""
    spec, fam = task['spec'], task['family']
    if fmt == 'open':
        return dict(task, format='open')
    if task['answers'] in (['yes'], ['no']):  # absence, relation, chart comparison: already yes/no
        return _mc(task, _stem(task['question']), task['answers'][0], ['no' if task['answers'][0] == 'yes' else 'yes'], rng, '|mc') \
            if fmt == 'mc' else dict(task, format='open')
    answer = rng.choice(task['answers'])
    if fam == 'count':
        c = int(answer); wrong = [str(n) for n in range(1, 6 if c <= 4 else c + 3) if n != c]  # 1-5 as before; 1..c+2 above 4
        if fmt == 'mc':
            return _mc(task, _stem(task['question']), answer, rng.sample(wrong, 3), rng, '|mc')
        k = c if rng.random() < .5 else int(rng.choice(wrong))
        return _yn(task, f'Are there exactly {k} {spec["object"]} in the image? Answer yes or no.', 'yes' if k == c else 'no', '|yn')
    if fam == 'depth':
        other = spec['b'] if answer == spec['a'] else spec['a']
        if fmt == 'mc':
            return _mc(task, _stem(task['question']), answer, [other], rng, '|mc')
        x, y = (answer, other) if rng.random() < .5 else (other, answer)
        return _yn(task, f'Is the {x} closer to the camera than the {y}? Every visible instance of one category is closer than every '
                         f'visible instance of the other. Answer yes or no.', 'yes' if x == answer else 'no', '|yn')
    if fam == 'chart':  # max / min / second: every other label is provably not the answer (strict order)
        wrong = [l for l in task['answer_vocabulary'] if l != answer]
        if fmt == 'mc':
            return _mc(task, _stem(task['question']), answer, rng.sample(wrong, min(3, len(wrong))), rng, '|mc')
        word = dict(max='highest', min='lowest', second='second highest')[spec['op']]; column = re.search(r'value of "(.*)"\?', task['question']).group(1)
        x = answer if rng.random() < .5 else rng.choice(wrong)
        return _yn(task, f'In the chart, is "{x}" the label with the {word} value of "{column}"? Answer yes or no.', 'yes' if x == answer else 'no', '|yn')
    if fam == 'ocr_rel':  # wrong options: lines strictly in the OPPOSITE direction of the anchor
        anchor = re.search(r'the text "(.*)"\?', task['question']).group(1)
        flipped = _text(dict(spec, direction=OPPOSITE[spec['direction']]), facts)
        wrong = [t for t in (flipped['answers'] if flipped else []) if t not in task['answers'] and t != anchor]
        if not wrong:
            return dict(task, format='open')
        if fmt == 'mc':
            return _mc(task, _stem(task['question']), answer, rng.sample(wrong, min(3, len(wrong))), rng, '|mc')
        x = answer if rng.random() < .5 else rng.choice(wrong)
        name = re.search(r'written directly (.*) the text', task['question']).group(1)
        return _yn(task, f'Is the text "{x}" written directly {name} the text "{anchor}"? Answer yes or no.', 'yes' if x == answer else 'no', '|yn')
    return dict(task, format='open')


REASONED_SUFFIX = '\nThink step by step, then give the final answer on the last line in the form "Answer: <answer>".'
_WORDS = dict(zero='0', one='1', two='2', three='3', four='4', five='5', six='6', seven='7', eight='8', nine='9', ten='10')


def candidate_lines(facts, vocab):
    """Every grammar line worth verifying on one image (for the reasoning pool; the Proposer never sees these)."""
    if facts['kind'] in ('clean', 'paste'):
        return [f'exists | {c}' for c in sorted(facts['present']) + sorted(facts['absent'])] + [f'count | {c}' for c in sorted(facts.get('count', {}))]
    if facts['kind'] == 'photo':
        seen = sorted({d['label'] for d in facts['detections']})
        absent = [c for c in vocab if c not in seen and facts['owl_max'].get(c, 1.) < ABSENT_MAX][:2]
        lines = [f'exists | {c}' for c in seen + absent] + [f'count | {c}' for c in seen]
        pairs = [(a, b) for i, a in enumerate(seen) for b in seen[i + 1:]]
        return lines + [f'closer | {a} | {b}' for a, b in pairs] + [f'relation | {a} | {r} | {b}' for a, b in pairs for r in DIRECTIONS]
    if facts['kind'] == 'text':
        return [f'text | {r} | {l["text"]}' for l in facts['lines'] if 0 < len(l['text'].split()) <= 6 for r in DIRECTIONS]
    parsed = parse_table(facts['table'])
    if not parsed or len(parsed[0]) != 2:
        return []
    column, labels = parsed[0][1], list(parsed[1])
    return [f'chart max | {column}', f'chart min | {column}'] + [f'chart greater | {column} | {x} | {y}' for x in labels for y in labels if x != y]


def reasoned_question(task):
    """The open question with the request to work it out step by step (plain prompt, not the short-answer Solver wrapper)."""
    return _stem(task['question']) + REASONED_SUFFIX


def final_answer(text):
    """The answer after the last 'Answer:' of a step-by-step solution, normalized; None if there is none."""
    i = text.rfind('Answer:')
    if i < 0:
        return None
    value = text[i + len('Answer:'):].strip().splitlines()
    value = _norm(value[0].replace('*', '').strip(' .\'`<>')) if value else ''
    return value or None


def answer_matches(task, answer):
    """Does a parsed final answer state the supported answer? yes/no: the first word; counts: the first number."""
    if answer is None:
        return False
    supported = {_norm(a) for a in task['answers']}
    if supported <= {'yes', 'no'}:
        return answer.split()[0].strip(',.') in supported
    if task['family'] == 'chart_diff':  # relaxed numeric match (ChartQA convention): within 5% of the supported value
        found = re.search(r'-?\d[\d,]*(?:\.\d+)?', answer); gold = float(task['answers'][0])
        return bool(found) and abs(float(found.group(0).replace(',', '')) - gold) <= .05 * abs(gold)
    if task['family'] == 'count':
        found = re.search(r'\b(\d+|' + '|'.join(_WORDS) + r')\b', answer)
        return bool(found) and _WORDS.get(found.group(1), found.group(1)) in supported
    return re.sub(r'^(the|a|an) ', '', answer) in {re.sub(r'^(the|a|an) ', '', a) for a in supported}


SHORT_INSTRUCTION = 'Answer the question using a single word or phrase.'
LETTER_INSTRUCTION = "Answer with the option's letter from the given choices directly."
_MC_TAIL = "Answer with the option's letter."


def solver_question(task):
    """The prompt the Solver practises on: the question with the usual short-answer instruction."""
    if task.get('format') == 'mc':
        if not task['question'].endswith(_MC_TAIL):
            raise ValueError('multiple-choice question without the letter instruction')
        return task['question'][:-len(_MC_TAIL)] + LETTER_INSTRUCTION
    return _stem(task['question']) + '\n' + SHORT_INSTRUCTION


def stated_answer(text):
    """What a free response answers: after its last 'Answer:' if any, else its last non-empty line; normalized."""
    if 'Answer:' in text:
        return final_answer(text)
    lines = [l for l in text.splitlines() if l.strip()]
    value = _norm(lines[-1].replace('*', '').strip(' .\'`<>')) if lines else ''
    return value or None


def solver_correct(task, text):
    """Does a sampled Solver response state the supported answer?"""
    said = stated_answer(text)
    if task.get('format') == 'mc':
        found = re.match(r'^\(?([a-d])\)?(?:[.:)]|\s|$)', said or '')
        return bool(found) and found.group(1) == task['answers'][0].casefold()
    return answer_matches(task, said)


def parse_open(line):
    """'ask | QUESTION' -> spec, or None (only the first non-empty line counts; the question may not contain '|')."""
    text = next((l for l in str(line).splitlines() if l.strip()), '')
    fields = [f.strip() for f in text.strip().strip('`').split('|')]
    if len(fields) != 2 or _norm(fields[0]) != 'ask' or not fields[1]:
        return None
    return dict(family='ask', question=' '.join(fields[1].split()))


def verify_open(line):
    """-> (verdict, spec, task) for an open line: 'open' when it is a question of 4-40 words ending in '?', not a yes/no
    question (first word not an auxiliary verb) and not mentioning an answer; 'unsupported' otherwise; 'malformed' if it is
    not an 'ask' line. The task has no answers: its pseudo-answer comes from the Solver's samples (consensus)."""
    spec = parse_open(line)
    if spec is None:
        return 'malformed', None, None
    q = spec['question']; words = q.split()
    if not (q.endswith('?') and OPEN_WORDS[0] <= len(words) <= OPEN_WORDS[1] and _norm(words[0]).strip(',') not in _YESNO_START
            and 'answer' not in _norm(q)):
        return 'unsupported', spec, None
    return 'open', spec, dict(task_id=key(spec), query_key=key(spec), family='open', format='open', question=q, answers=None, spec=spec)


def open_question(task):
    """The prompt the Solver answers an open question with: think briefly, then 'Answer: ...' on the last line."""
    return task['question'] + OPEN_SUFFIX


def open_answer(text):
    """The normalized final answer of a response to an open question (None without an 'Answer:' line): case, articles,
    surrounding punctuation, number words up to ten and thousands separators do not matter."""
    value = final_answer(text)
    if value is None:
        return None
    value = re.sub(r'^(the|a|an) ', '', value.strip(' .,;:!?'))
    value = re.sub(r'(?<=\d),(?=\d{3}\b)', '', value)
    return _WORDS.get(value, value) or None


def consensus(answers, samples):
    """(pseudo-answer, its count): the answer stated by a strict majority of the samples (more than half of them, missing
    answers included in the count of samples), else (None, count of the most common answer)."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None, 0
    top, n = counts.most_common(1)[0]
    return (top if 2 * n > samples else None), n


def photo_facts(detections, owl, depth):
    """Compact per-photo facts for the bank: RT-DETRv2 >= .85, OWLv2 max scores and counts, box nearness."""
    det = [d for d in detections if d['score'] >= .85]
    counts = Counter(b['label'] for b in owl['boxes'] if b['score'] >= OWL_COUNT_SCORE)
    return dict(kind='photo', detections=det, owl_max=owl['max_score'], owl_counts=dict(counts),
                nearness={d['id']: depth['nearness'][d['id']] for d in det if d['id'] in depth['nearness']})


def text_facts(ocr):
    def span(quad):
        xs, ys = quad[0::2], quad[1::2]
        return [min(xs), min(ys), max(xs), max(ys)]
    return dict(kind='text', lines=[dict(text=l['text'], box=span(l['quad'])) for l in ocr['lines']])


def chart_facts(chart):
    return dict(kind='chart', table=chart['table'])


def self_check():
    vocab = ['cat', 'dog', 'person', 'cup']
    det = [dict(id='a', label='cat', box=[.05, .1, .2, .3], score=.95), dict(id='b', label='dog', box=[.5, .5, .9, .9], score=.9),
           dict(id='c', label='person', box=[.3, .2, .45, .9], score=.9), dict(id='d', label='person', box=[.6, .1, .7, .4], score=.9)]
    photo = dict(kind='photo', detections=det, owl_max={'cat': .9, 'dog': .9, 'person': .9, 'cup': .01},
                 owl_counts={'cat': 1, 'dog': 1, 'person': 2}, nearness={'a': 2., 'b': 10., 'c': 3., 'd': 2.2})
    cases = [('exists | cat', 'valid', ['yes']), ('Exists | CUP', 'valid', ['no']), ('exists | horse', 'malformed', None),
             ('count | person', 'valid', ['2']), ('closer | dog | cat', 'valid', ['dog']), ('closer | cat | person', 'unsupported', None),
             ('relation | cat | left of | dog', 'valid', ['yes']), ('relation | dog | left of | cat', 'valid', ['no']),
             ('relation | cat | above | person', 'unsupported', None), ('chart max | Sales', 'unsupported', None), ('hello', 'malformed', None)]
    for line, verdict, answers in cases:
        v, spec, task = verify(line, photo, vocab)
        assert v == verdict and (task['answers'] if task else None) == answers, (line, v, task)
    chart = dict(kind='chart', table='Characteristic | Sales <0x0A> 2019 | 5 <0x0A> 2018 | 7 <0x0A> 2017 | 6')
    assert verify('chart max | sales', chart, vocab)[2]['answers'] == ['2018']
    assert verify('chart greater | Sales | 2019 | 2017', chart, vocab)[2]['answers'] == ['no']
    assert verify('chart min | Profit', chart, vocab)[0] == 'unsupported'
    text = dict(kind='text', lines=[dict(text='EXIT', box=[.4, .4, .6, .5]), dict(text='Gate 4', box=[.4, .55, .6, .65])])
    assert verify('text | below | exit', text, vocab)[2]['answers'] == ['Gate 4']
    assert verify('text | above | exit', text, vocab)[0] == 'unsupported'
    assert len({key(parse(l, vocab)) for l in ('count | cat', 'count|Cat', ' count | cat ')}) == 1
    assert key(parse('closer | dog | cat', vocab)) == key(parse('closer | cat | dog', vocab))
    import random as _r
    rng = _r.Random(0); checked = 0
    tasks = [(verify(l, photo, vocab)[2], photo) for l in ('exists | cat', 'count | person', 'closer | dog | cat', 'relation | cat | left of | dog')]
    tasks += [(verify('chart max | sales', chart, vocab)[2], chart), (verify('chart greater | Sales | 2019 | 2017', chart, vocab)[2], chart)]
    text2 = dict(kind='text', lines=text['lines'] + [dict(text='WAY OUT', box=[.4, .2, .6, .3])])
    tasks += [(verify('text | below | exit', text2, vocab)[2], text2)]
    letters = Counter()
    for _ in range(200):
        for t, f in tasks:
            for fmt in FORMATS:
                r = render(t, f, fmt, rng); checked += 1
                assert len(r['answers']) == 1 or r['format'] == 'open'
                if r['format'] == 'mc':
                    opt = dict(zip('ABCD', r['options'])); correct = opt[r['answers'][0]]; letters[r['answers'][0]] += 1
                    assert correct in t['answers'] and all(o not in t['answers'] for l, o in opt.items() if l != r['answers'][0]), r
                    assert r['question'].endswith("Answer with the option's letter.") and 'Answer with the label' not in r['question']
                if r['format'] == 'yesno' and t['family'] == 'count':
                    k = int(re.search(r'exactly (\d)', r['question']).group(1)); assert (r['answers'] == ['yes']) == (str(k) == t['answers'][0])
                if r['format'] == 'yesno' and t['family'] == 'depth':
                    x = re.search(r'Is the (\w+) closer', r['question']).group(1); assert (r['answers'] == ['yes']) == (x in t['answers'])
                assert r['task_id'] != t['task_id'] or r['format'] == 'open'
    assert render(tasks[-1][0], text, 'mc', rng)['format'] == 'open'  # no provably wrong line -> open form
    lines = candidate_lines(photo, vocab); verdicts = Counter(verify(l, photo, vocab)[0] for l in lines)
    assert 'exists | cup' in lines and 'count | person' in lines and verdicts['valid'] >= 8 and not verdicts['malformed'], verdicts
    assert {verify(l, chart, vocab)[0] for l in candidate_lines(chart, vocab)} == {'valid'} and len(candidate_lines(chart, vocab)) == 8
    assert all(verify(l, text2, vocab)[0] != 'malformed' for l in candidate_lines(text2, vocab))
    t_count, t_depth, t_ocr = (verify(l, f, vocab)[2] for l, f in (('count | person', photo), ('closer | dog | cat', photo), ('text | below | exit', text2)))
    assert reasoned_question(t_count) == 'How many person are in the image?' + REASONED_SUFFIX
    assert final_answer('Two people stand.\nAnswer: **2**.') == '2' and final_answer('no tag') is None and final_answer('Answer:') is None
    for task, said, ok in ((t_count, 'two', True), (t_count, 'there are 2 people', True), (t_count, 'none', False), (t_count, '3', False),
                           (verify('exists | cat', photo, vocab)[2], 'yes, there is', True), (verify('exists | cat', photo, vocab)[2], 'no', False),
                           (t_depth, 'the dog', True), (t_depth, 'cat', False), (t_ocr, 'gate 4', True), (t_ocr, 'way out', False)):
        assert answer_matches(task, final_answer('steps\nAnswer: ' + said)) == ok, (task['question'], said)
    assert prompt(vocab, 'count').endswith('format: count | OBJECT') and prompt(vocab) == PROPOSER_PROMPT.format(objects=', '.join(vocab))
    assert [head(parse(l, vocab)) for l in ('count | cat', 'chart min | Sales', 'text | below | EXIT')] == ['count', 'chart min', 'text']
    assert all(set(f) <= set(FAMILY_FORMATS) for f in KIND_FAMILIES.values())
    assert min(letters[l] for l in 'AB') > .3 * max(letters.values()), letters  # correct letter spread across options
    near = lambda line, f: near_miss(parse(line, vocab), f)
    near_cases = [('count | cup', photo, 0.), ('closer | cat | person', photo, 1.), ('closer | cat | cup', photo, .5),
                  ('relation | cat | above | person', photo, .75), ('relation | cup | above | horse', photo, None), ('exists | cup', photo, 0.),
                  ('text | above | gate', text2, 2 / 3), ('text | above | The sign in the image', text2, 0.), ('text | above | EXIT', photo, 0.),
                  ('chart min | Sales', chart, .5), ('chart greater | Sales | 2019 | 2016', chart, .75), ('chart max | Profit', chart, 0.),
                  ('count | person', chart, 0.)]
    for line, f, want in near_cases:
        if want is None:
            assert parse(line, vocab) is None
        else:
            assert abs(near(line, f) - want) < 1e-12, (line, near(line, f))
    assert all(0 <= near(l, f) <= 1 for f in (photo, text2, chart) for l in candidate_lines(photo, vocab) + candidate_lines(text2, vocab) + candidate_lines(chart, vocab))
    # multi-step chart types: only with multi=True, verified from the same table
    frac = dict(kind='chart', table='Year | Rate <0x0A> A | 5.5 <0x0A> B | 7.25 <0x0A> C | 1')
    flat = dict(kind='chart', table='Year | Rate <0x0A> A | 3 <0x0A> B | 3')
    multi_cases = [('chart diff | Sales | 2019 | 2018', chart, 'valid', ['2']), ('chart diff | sales | 2017 | 2019', chart, 'valid', ['1']),
                   ('chart diff | Sales | 2019 | 2016', chart, 'unsupported', None), ('chart diff | Profit | 2019 | 2018', chart, 'unsupported', None),
                   ('chart range | Sales', chart, 'valid', ['2']), ('chart range | profit', chart, 'unsupported', None),
                   ('chart diff | Rate | A | B', frac, 'valid', ['1.75']), ('chart diff | Rate | A | C', frac, 'valid', ['4.5']),
                   ('chart range | Rate', frac, 'valid', ['6.25']), ('chart range | Rate', flat, 'unsupported', None),
                   ('chart diff | Rate | A | B', flat, 'unsupported', None), ('chart range | Sales', photo, 'unsupported', None)]
    for line, f, verdict, answers in multi_cases:
        v, spec, task = verify(line, f, vocab, multi=True)
        assert v == verdict and (task['answers'] if task else None) == answers, (line, v, task)
        assert task is None or task['family'] in MULTI_STEP
        assert verify(line, f, vocab)[0] == 'malformed' and parse(line, vocab) is None, line  # off unless declared
    assert key(parse('chart diff | Sales | 2018 | 2019', vocab, True)) == key(parse('chart diff | Sales | 2019 | 2018', vocab, True))
    assert [head(parse(l, vocab, True)) for l in ('chart diff | S | a | b', 'chart range | S')] == list(MULTI_FORMATS)
    assert all(set(f) <= set(FAMILY_FORMATS) | set(MULTI_FORMATS) for f in MULTI_KIND_FAMILIES.values())
    assert MULTI_KIND_FAMILIES['photo'] == KIND_FAMILIES['photo'] and MULTI_KIND_FAMILIES['text'] == KIND_FAMILIES['text']
    assert prompt(vocab, 'chart range', multi=True).endswith('format: ' + MULTI_FORMATS['chart range']) and prompt(vocab, multi=False) == prompt(vocab)
    assert all(f in prompt(vocab, multi=True) for f in MULTI_FORMATS.values()) and not any(f in prompt(vocab) for f in MULTI_FORMATS.values())
    near_multi = [('chart diff | Sales | 2019 | 2016', chart, .75), ('chart range | Profit', chart, 0.), ('chart diff | Sales | x | y', chart, .5),
                  ('chart range | Sales', photo, 0.)]
    for line, f, want in near_multi:
        assert abs(near_miss(parse(line, vocab, True), f) - want) < 1e-12, (line, near_miss(parse(line, vocab, True), f))
    t_cdiff = verify('chart diff | Sales | 2019 | 2018', chart, vocab, True)[2]
    assert render(t_cdiff, chart, 'mc', rng)['format'] == 'open' and render(t_cdiff, chart, 'yesno', rng)['format'] == 'open'
    # the Solver's practice prompt and answer check
    t_exists = verify('exists | cat', photo, vocab)[2]
    assert solver_question(t_count) == 'How many person are in the image?\n' + SHORT_INSTRUCTION
    assert solver_question(t_exists) == 'Is there a cat in the image?\n' + SHORT_INSTRUCTION
    assert solver_question(t_cdiff) == 'In the chart, what is the difference between the value of "Sales" for "2018" and for "2019"?\n' + SHORT_INSTRUCTION
    t_mc = render(t_count, photo, 'mc', rng); letter = t_mc['answers'][0]; other = next(l for l in 'ABCD' if l != letter)
    assert solver_question(t_mc).endswith('\n' + LETTER_INSTRUCTION) and 'Options:' in solver_question(t_mc)
    practice = [(t_count, '2', True), (t_count, 'There are 2 people.', True), (t_count, 'Looking at the image...\nAnswer: 3', False),
                (t_count, 'Looking at the image there are', False), (t_exists, 'Yes', True), (t_exists, 'No.', False), (t_mc, letter, True),
                (t_mc, f'{letter}. 2', True), (t_mc, f'({letter})', True), (t_mc, other, False), (t_mc, f'The answer is {letter}', False),
                (t_cdiff, '2', True), (t_cdiff, '2.08', True), (t_cdiff, '3', False), (t_cdiff, 'The difference is 2.', True), (t_cdiff, '-2', False),
                (t_ocr, 'Gate 4', True), (t_ocr, 'WAY OUT', False), (t_depth, 'The dog.', True), (t_depth, 'cat', False), (t_count, '', False)]
    for task, said, ok in practice:
        assert solver_correct(task, said) == ok, (task['question'], said)
    # harder chart types: only with multi=2; multi=True (v5) and multi=False runs are unchanged
    five = dict(kind='chart', table='Year | Sales <0x0A> A | 5 <0x0A> B | 9 <0x0A> C | 7 <0x0A> D | 7 <0x0A> E | 1')
    tie = dict(kind='chart', table='Year | Sales <0x0A> A | 9 <0x0A> B | 9 <0x0A> C | 7')
    many = dict(kind='chart', table='Year | Sales <0x0A> ' + ' <0x0A> '.join(f'Y{i} | {i}' for i in range(11)))
    ms = dict(kind='chart', table='Age | Men | Women <0x0A> 18-29 | 30.5 | 41 <0x0A> 30-49 | 22 | 22 <0x0A> 50+ | 12 | 15')
    hard_cases = [('chart mean | Sales', five, 'valid', ['5.8'], 'chart_diff'), ('chart mean | sales', chart, 'valid', ['6'], 'chart_diff'),
                  ('chart mean | Sales', many, 'unsupported', None, None), ('chart mean | Profit', five, 'unsupported', None, None),
                  ('chart second | Sales', chart, 'valid', ['2017'], 'chart'), ('chart second | Sales', five, 'unsupported', None, None),
                  ('chart second | Sales', tie, 'unsupported', None, None), ('chart above | Sales | A', five, 'valid', ['3'], 'chart_diff'),
                  ('chart above | Sales | E', five, 'valid', ['4'], 'chart_diff'), ('chart above | Sales | C', five, 'unsupported', None, None),
                  ('chart above | Sales | B', five, 'unsupported', None, None), ('chart above | Sales | Z', five, 'unsupported', None, None),
                  ('chart gap | 18-29 | Men | Women', ms, 'valid', ['10.5'], 'chart_diff'), ('chart gap | 50+ | women | men', ms, 'valid', ['3'], 'chart_diff'),
                  ('chart gap | 30-49 | Men | Women', ms, 'unsupported', None, None), ('chart gap | 18-29 | Men | Kids', ms, 'unsupported', None, None),
                  ('chart gap | 2019 | Sales | Sales', chart, 'malformed', None, None), ('chart gap | 2019 | Sales | Profit', chart, 'unsupported', None, None),
                  ('chart mean | Sales', photo, 'unsupported', None, None), ('chart max | Men', ms, 'unsupported', None, None)]
    for line, f, verdict, answers, family in hard_cases:
        v, spec, task = verify(line, f, vocab, multi=2)
        assert v == verdict and (task['answers'] if task else None) == answers and (task['family'] if task else None) == family, (line, v, task)
        assert verify(line, f, vocab, multi=True)[0] in ('malformed', 'unsupported') and parse(line, vocab, True) in (None, parse(line, vocab, True))
        if v != 'malformed' and not line.startswith('chart max'):
            assert parse(line, vocab, True) is None and parse(line, vocab) is None, line  # off unless declared
    assert key(parse('chart gap | 50+ | Women | Men', vocab, 2)) == key(parse('chart gap | 50+ | Men | Women', vocab, 2))
    assert [head(parse(l, vocab, 2)) for l in ('chart mean | S', 'chart second | S', 'chart above | S | a', 'chart gap | a | S | T')] == list(HARD_FORMATS)
    assert kind_families(False) is KIND_FAMILIES and kind_families(True) is MULTI_KIND_FAMILIES and kind_families(2) is HARD_KIND_FAMILIES
    assert HARD_KIND_FAMILIES['chart'] == MULTI_KIND_FAMILIES['chart'] + tuple(HARD_FORMATS) and HARD_KIND_FAMILIES['photo'] == KIND_FAMILIES['photo']
    assert all(f in prompt(vocab, multi=2) for f in list(MULTI_FORMATS.values()) + list(HARD_FORMATS.values()))
    assert not any(f in prompt(vocab, multi=True) for f in HARD_FORMATS.values()) and prompt(vocab, 'chart gap', 2).endswith(HARD_FORMATS['chart gap'])
    assert prompt(vocab, 'chart range', multi=True) == prompt(vocab, 'chart range', multi=1)
    near_hard = [('chart mean | Sales', chart, .5), ('chart second | Profit', chart, 0.), ('chart above | Sales | 2019', chart, .75),
                 ('chart above | Sales | 1999', chart, .5), ('chart gap | 18-29 | Men | Kids', ms, .5), ('chart gap | 70+ | Men | Women', ms, .5),
                 ('chart gap | 2019 | Sales | Profit', chart, 0.), ('chart mean | Men', ms, 0.)]
    for line, f, want in near_hard:
        assert abs(near_miss(parse(line, vocab, 2), f) - want) < 1e-12, (line, near_miss(parse(line, vocab, 2), f))
    t_second = verify('chart second | Sales', chart, vocab, 2)[2]; t_gap = verify('chart gap | 18-29 | Men | Women', ms, vocab, 2)[2]
    for _ in range(20):
        yn = render(t_second, chart, 'yesno', rng); mc = render(t_second, chart, 'mc', rng)
        x = re.search(r'is "(.*)" the label with the second highest value of "Sales"', yn['question']).group(1)
        assert yn['answers'] == ['yes' if x == '2017' else 'no'] and mc['options'][ord(mc['answers'][0]) - 65] == '2017' and len(mc['options']) == 3
    assert render(t_gap, ms, 'mc', rng)['format'] == 'open' and solver_question(t_gap).endswith('for "18-29"?\n' + SHORT_INSTRUCTION)
    hard_practice = [(t_gap, '10.5', True), (t_gap, '10', True), (t_gap, '11.5', False), (t_second, '2017', True), (t_second, '2018', False),
                     (verify('chart above | Sales | A', five, vocab, 2)[2], '3 labels', True), (verify('chart above | Sales | A', five, vocab, 2)[2], '2', False)]
    for task, said, ok in hard_practice:
        assert solver_correct(task, said) == ok, (task['question'], said)
    # open questions (v7): checked only for form; pseudo-answer = strict majority of the Solver's samples
    open_cases = [('ask | How many cups are on the table?', 'open'), ('ASK | What color is the bus behind the car?', 'open'),
                  ('ask | Is there a cat?', 'unsupported'), ('ask | Does the man wear a hat?', 'unsupported'), ('ask | What colour is it', 'unsupported'),
                  ('ask | Why?', 'unsupported'), ('ask | What is the answer to the sum shown?', 'unsupported'),
                  ('ask | ' + 'very ' * 40 + 'big?', 'unsupported'), ('ask | What | is this?', 'malformed'), ('ask |', 'malformed'),
                  ('count | cat', 'malformed'), ('How many cups are there?', 'malformed'), ('ask | What is written on the sign?\nexists | cat', 'open')]
    for line, verdict in open_cases:
        v, spec, task = verify_open(line)
        assert v == verdict and (task is not None) == (v == 'open') and (spec is None) == (v == 'malformed'), (line, v)
        if task:
            assert task['family'] == 'open' and task['answers'] is None and head(spec) == 'ask' and open_question(task).endswith(OPEN_SUFFIX)
            assert near_miss(spec, photo) == 0. and parse(line, vocab, 2) is None
    assert key(parse_open('ask |  How many  cups?')) == key(parse_open('ask | How many cups?')) != key(parse_open('ask | How many cats?'))
    for said, want in (('Looking closely.\nAnswer: Two.', '2'), ('Answer: the Red', 'red'), ('Answer: **1,250**', '1250'), ('Answer: 3.5', '3.5'),
                       ('I think red', None), ('Answer: a dog', 'dog'), ('Answer:', None), ('Answer: 1,25', '1,25')):
        assert open_answer(said) == want, (said, open_answer(said))
    for answers, want in ((['red', 'red', 'red', 'blue', None], ('red', 3)), (['red', 'red', 'blue', 'blue', None], (None, 2)),
                          (['red', 'red', None, None, None], (None, 2)), ([None] * 5, (None, 0)), (['2'] * 5, ('2', 5)), (['a', 'a', 'b', 'b'], (None, 2)),
                          (['a', 'a', 'a', 'b'], ('a', 3))):
        assert consensus(answers, len(answers)) == want, (answers, consensus(answers, len(answers)))
    po = prompt(vocab, 'ask', 2, opened=True)
    assert OPEN_LINE in po and po.endswith('format: ' + OPEN_FORMAT) and po.index(OPEN_LINE) > po.index(HARD_FORMATS['chart gap'])
    assert prompt(vocab, 'count', 2, opened=True).replace(OPEN_LINE + '\n', '') == prompt(vocab, 'count', 2) and OPEN_LINE not in prompt(vocab, None, 2)
    # clean kinds (9 Nov 2026): look-ups in the confirmed sets only
    clean = dict(kind='clean', present=['cat'], absent=['cup'])
    paste = dict(kind='paste', present=['dog'], absent=['cup'], count={'dog': 6})
    clean_cases = [('exists | cat', clean, 'valid', ['yes']), ('exists | cup', clean, 'valid', ['no']), ('exists | dog', clean, 'unsupported', None),
                   ('count | cat', clean, 'unsupported', None), ('closer | cat | cup', clean, 'unsupported', None), ('exists | horse', clean, 'malformed', None),
                   ('count | dog', paste, 'valid', ['6']), ('count | cup', paste, 'unsupported', None), ('exists | dog', paste, 'valid', ['yes']),
                   ('exists | cup', paste, 'valid', ['no']), ('exists | person', paste, 'unsupported', None), ('chart max | Sales', paste, 'unsupported', None)]
    for line, f, verdict, answers in clean_cases:
        v, spec, task = verify(line, f, vocab)
        assert v == verdict and (task['answers'] if task else None) == answers, (line, v, task)
    six = verify('count | dog', paste, vocab)[2]
    assert six['family'] == 'count' and six['answer_vocabulary'] == list(CLEAN_COUNTS) and verify('exists | cup', paste, vocab)[2]['family'] == 'absence'
    for _ in range(50):
        r = render(six, paste, 'mc', rng); opt = dict(zip('ABCD', r['options']))
        assert opt[r['answers'][0]] == '6' and len(set(r['options'])) == 4 and all(1 <= int(o) <= 8 for o in r['options']), r
        y = render(six, paste, 'yesno', rng); k = int(re.search(r'exactly (\d)', y['question']).group(1))
        assert (y['answers'] == ['yes']) == (k == 6) and 1 <= k <= 8
    for task, said, ok in ((six, '6', True), (six, 'six', True), (six, '5', False)):
        assert answer_matches(task, final_answer('Answer: ' + said)) == ok
    assert near_miss(parse('count | dog', vocab), paste) == 0. and near_miss(parse('exists | dog', vocab), clean) == 0.
    assert {verify(l, paste, vocab)[0] for l in candidate_lines(paste, vocab)} == {'valid'} and len(candidate_lines(clean, vocab)) == 2
    assert prompt(vocab, 'exists', kind='clean') == prompt(vocab, 'exists') + CLEAN_HINTS['clean']['exists'] and prompt(vocab, 'exists', kind='photo') == prompt(vocab, 'exists')
    assert prompt(vocab, 'count', kind='paste').endswith('miscount.') and prompt(vocab, 'count', 2, True, kind='chart') == prompt(vocab, 'count', 2, True)
    assert KIND_FAMILIES['clean'] == ('exists',) and HARD_KIND_FAMILIES['paste'] == ('count',)
    return dict(status='PASS', cases=len(cases) + 6 + 16 + len(near_cases) + len(multi_cases) + len(near_multi) + len(practice)
                + len(hard_cases) + len(near_hard) + len(hard_practice) + len(open_cases) + 8 + 7 + len(clean_cases) + 6,
                rendered=checked, mc_correct_letters=dict(letters))


if __name__ == '__main__':
    print(json.dumps(self_check()))
