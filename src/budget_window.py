"""One training window of budget self-distillation (config key budget_distill; arms generative_learned / generative_frozen).

The measured gap (runs/budget_probe_20261026, 28 Oct 2026): under the evaluator's direct-answer instructions and token caps
the base model often starts reasoning and is cut off; the same model, allowed to finish, answers those questions much
better (803 cut benchmark answers: avg11 75.58 -> 78.50 when replaced by its own finished answers). On its own questions
about unlabeled training images the gap is frequent (A-D questions cut at 64 tokens 77% of the time). This window teaches
the Solver to give, within the cap, the answer it reaches without one. No label of any kind is read.

Per window, the four teaching images of the bank schedule:
 1. Writer (Proposer adapter) writes K=4 questions per image from the image alone: two multiple choice (A-D), two with a
    numeric answer (WRITE prompts, temperature 1, seeded). A line that does not parse is malformed.
 2. Student rollouts: G samples of the current Solver (temperature 1) with the test-time instruction and cap (ASK, CAP).
    If all G finish and state the same answer the question is 'consistent' (q = 1; nothing to teach, step 3 skipped).
 3. Privileged solution: the BASE model (every adapter disabled) answers greedily with the same instruction and a long cap
    (long_tokens); if it finishes, a second greedy base call reads its final answer (FINAL_PROMPT). Finished with a parsable
    final answer = verified; that answer is the label (never shown to the student); q = share of rollouts that finish and
    state it. The base, not the current Solver, writes the solution: in the 28 Oct smoke the Solver's own long answers
    became as short as its capped ones within two updates, so its 'solution' carried nothing beyond its answer.
 4. Writer reward: verified 4q(1-q); consistent, or valid but unverified, 0; malformed -1; a repeat of an earlier question on the same
    image loses DUPLICATE_PENALTY. Advantage: leave-one-out within the image's same-format pair.
 5. Solver: one update of on-policy self-distillation (OPST, arXiv 2610.32770) on every rollout of every verified question
    with q < 1 (questions the student already always answers right are skipped, OPST's consensus gate). The teacher is
    the base model (every adapter disabled) given the privileged solution before the same question (TEACHER_PROMPT);
    loss = per-token skewed Jensen-Shannon divergence D_alpha(p_student || q_teacher) averaged over the rollout's tokens,
    divided by the number of distilled rollouts. The frozen base teacher keeps the Solver anchored to the base model.
    gate = 'cut' (30 Oct 2026; budget_main_20261028 with gate 'all' made the Solver answer at once everywhere: on the items
    the base finishes it lost 0.3-0.8 avg11, MMMU -3 to -7, while on the items the base cuts it only matched a prefilled
    'Answer:'): a rollout cut at the cap, of a verified question, is distilled to the privileged teacher; every finished
    rollout of every measured question is distilled to the plain base model (same prompt, no solution), which keeps the
    Solver's behaviour where it already finishes. Cut rollouts of questions without a label are not used.
 6. Writer (learned arm only): one REINFORCE step, loss = -sum_n A_n log pi(line_n | image, prompt) / N. The frozen arm runs
    1-5 identically (its rewards are recorded) and never updates the writer.

Config: budget_distill = {samples G, long_tokens, alpha[, gate 'all' (default) | 'cut']}.
"""
import math
import random
import re

from .curriculum_train import address_seed, gathered, mine, require, shared, state_hash, with_rng

K, WRITE_TOKENS, FINAL_TOKENS = 4, 256, 32
FORMATS = ('mc', 'mc', 'number', 'number')  # line k of an image asks for FORMATS[k]; pairs (0,1) and (2,3)
R_MALFORMED, DUPLICATE_PENALTY = -1., .25
REPLAY_TOLERANCE = .05  # sampled vs recomputed token log-probabilities (the toy self-check cannot reproduce them)
WRITE = {
    'mc': ('Look at the image. Write one hard multiple-choice question about it that needs careful counting, reading values '
           'or text, comparing, or a short calculation. Write the question on the first line, then four options, one per line, '
           'starting with "A.", "B.", "C.", "D.". Exactly one option must be correct. Do not give the answer.'),
    'number': ('Look at the image. Write one hard question about it whose answer is a single number and that needs careful '
               'counting, reading values, or a short calculation. Write only the question, on one line. Do not give the answer.'),
}
ASK = {'mc': "Answer with the option's letter from the given choices directly.", 'number': 'Answer the question with a single number.'}
CAP = {'mc': 64, 'number': 128}
FINAL_PROMPT = '{prompt}\n\nA worked solution to this question:\n{solution}\n\nReply with only the final answer, in the format the question asks for.'
TEACHER_PROMPT = 'A worked solution to the question below (use it, but do not mention it):\n{solution}\n\n{prompt}'


def parse(fmt, text):
    """A written line -> the question text shown to the Solver, or None (malformed)."""
    lines = [l.strip() for l in str(text).strip().splitlines() if l.strip()]
    if not lines:
        return None
    q = lines[0].strip('*" ')
    if fmt == 'number':
        return q if q.endswith('?') and 4 <= len(q.split()) <= 60 else None
    options = {}
    for l in lines[1:]:
        m = re.match(r'^\**\(?([A-D])[\.\)]\**\s*(.+)$', l)
        if m and m.group(1) not in options:
            options[m.group(1)] = m.group(2).strip()
    if not q.endswith('?') or list(options) != list('ABCD') or len(set(options.values())) != 4:
        return None
    return q + '\n' + '\n'.join(f'{k}. {v}' for k, v in options.items())


def answer(fmt, text):
    """The answer a reply states: a letter A-D or a number string; None if it states none."""
    t = str(text).strip()
    if fmt == 'mc':
        m = re.match(r'^[\*\s\(]*([A-D])(?=[\.\):\*,\n]|\s*$)', t)
        if m:
            return m.group(1)
        found = re.findall(r'[Aa]nswer[^A-Za-z0-9]{0,20}\(?\**([A-D])(?![A-Za-z])', t)
        return found[-1] if found else None
    numbers = re.findall(r'-?\d[\d,]*\.?\d*', t.replace('−', '-'))
    if not numbers:
        return None
    value = (numbers[0] if len(t) <= 24 else numbers[-1]).replace(',', '').rstrip('.')
    try:
        return repr(float(value))
    except ValueError:
        return None


def skewed_jsd(student_logits, teacher_logits, alpha, torch):
    """Per-token D_alpha(p || q) = alpha KL(q || m) + (1 - alpha) KL(p || m), m = alpha q + (1 - alpha) p (generalized JSD of
    GKD, Agarwal et al. 2024; OPST eq. 5 prints m = (1 - alpha) q + alpha p, but its stated limits, D / alpha -> KL(q || p) as
    alpha -> 0 and D / (1 - alpha) -> KL(p || q) as alpha -> 1, and its bound H(alpha) hold only for this mixture).
    p = student, q = teacher; alpha = 0.8 leans to the mode-seeking reverse KL."""
    lp = torch.log_softmax(student_logits.double(), dim=-1); lq = torch.log_softmax(teacher_logits.double(), dim=-1)
    lm = torch.logsumexp(torch.stack((lq + math.log(alpha), lp + math.log(1 - alpha))), dim=0)
    return alpha * (lq.exp() * (lq - lm)).sum(-1) + (1 - alpha) * (lp.exp() * (lp - lm)).sum(-1)


def _summary(rows, samples):
    verified = [r for r in rows if r['verdict'] == 'verified']
    out = dict(lines=len(rows), valid=sum(r['verdict'] != 'malformed' for r in rows), verified=len(verified),
               consistent=sum(r['verdict'] == 'consistent' for r in rows),
               long_runs=sum(r.get('long_tokens') is not None for r in rows), long_finished=sum(bool(r.get('long_finished')) for r in rows),
               mean_q=sum(r['q'] for r in verified) / len(verified) if verified else None,
               distilled_questions=sum(r['q'] < 1 for r in verified), rollouts=len(samples),
               cut_rollouts=sum(not s['terminated'] for s in samples),
               mean_rollout_tokens=sum(len(s['token_ids']) for s in samples) / len(samples) if samples else None)
    for fmt in ('mc', 'number'):
        mine_ = [s for s in samples if s['format'] == fmt]
        out[fmt] = dict(verified=sum(r['format'] == fmt for r in verified), rollouts=len(mine_), cut=sum(not s['terminated'] for s in mine_),
                        right=sum(s['right'] for s in mine_))
    return out


def collect_budget_window(model, prepared, w, open_image, guard, live, state, bound, anchor_targets, dist=None):
    cfg, worker = prepared['cfg'], prepared['worker']; bd = cfg['budget_distill']
    seed, learned = worker['seed'], worker['proposer'] == 'generative_learned'; G, alpha = bd['samples'], bd['alpha']
    calls_before = dict(model.calls); torch = model.torch
    def role_hash(role):
        return state_hash(model.capture_role(role, include_rng=False))
    incoming_p = role_hash('proposer'); initial_steps = dict(model.steps)
    contexts = prepared['schedules']['contexts'][w % len(prepared['schedules']['contexts'])]
    events = [dict(kind='window_start', window=w, solver_state=role_hash('solver'), proposer_state=incoming_p, contexts=contexts,
                   logical_steps=initial_steps, credit_state=dict(state))]

    # 1. the writer writes K lines per image, from the image alone
    def write_work():
        rows = []
        for item, context in enumerate(contexts):
            for k in range(K):
                n = item * K + k
                if not mine(dist, n):
                    continue
                guard(); live('proposer_generation', window=w, item=item, sample=k)
                prompt = WRITE[FORMATS[k]]
                with open_image(context['image_id']) as image:
                    raw = with_rng(model, lambda: model.generation(image, prompt, WRITE_TOKENS, seed=address_seed(seed, 'budget', w, item, k), role='proposer'))
                rows.append(dict(item=n, image=item, sample=k, image_id=context['image_id'], format=FORMATS[k], group=item * 2 + k // 2,
                                 prompt=prompt, text=raw['text'], token_ids=raw['token_ids'], token_logprobs=raw.get('token_logprobs'),
                                 terminated=bool(raw['terminated'])))
        return rows
    lines = gathered(dist, shared(dist, write_work))
    require([r['item'] for r in lines] == list(range(len(contexts) * K)), 'complete proposal population')
    for r in lines:
        r['question'] = parse(r['format'], r['text']) if r['terminated'] else None
        r['verdict'] = 'valid' if r['question'] else 'malformed'
    valid = [r for r in lines if r['verdict'] == 'valid']

    # 2-3. privileged solution and label, then the student's rollouts under the test-time instruction and cap
    def measure_work():
        out = []
        for j, r in enumerate(valid):
            if not mine(dist, j):
                continue
            guard(); live('question_measure', window=w, item=r['item'])
            fmt = r['format']; prompt = r['question'] + '\n' + ASK[fmt]
            with open_image(r['image_id']) as image:
                rollouts = []
                for g in range(G):
                    raw = with_rng(model, lambda: model.generation(image, prompt, CAP[fmt], seed=address_seed(seed, 'budget_rollout', w, r['item'], g), role='solver'))
                    rollouts.append(dict(token_ids=raw['token_ids'], token_logprobs=raw['token_logprobs'], text=raw['text'],
                                         terminated=bool(raw['terminated']), stated=answer(fmt, raw['text']) if raw['terminated'] else None))
                stated = {x['stated'] for x in rollouts}
                consistent = all(x['terminated'] for x in rollouts) and len(stated) == 1 and None not in stated
                long, label, final = None, None, None
                if not consistent:  # the untrained model's own answer without the cap (greedy: no RNG drawn), then its final answer
                    long = model.generation(image, prompt, bd['long_tokens'], role='solver', base=True)
                    if long['terminated']:
                        final = model.generation(image, FINAL_PROMPT.format(prompt=prompt, solution=long['text']), FINAL_TOKENS, role='solver', base=True)['text']
                        label = answer(fmt, final)
            out.append(dict(item=r['item'], prompt=prompt, consistent=consistent, solution=long['text'] if label is not None else None,
                            long_tokens=len(long['token_ids']) if long else None, long_finished=bool(long and long['terminated']),
                            final=final, label=label, rollouts=rollouts))
        return out
    measured = {m['item']: m for m in gathered(dist, shared(dist, measure_work))}
    require(set(measured) == {r['item'] for r in valid}, 'every valid question measured')
    require(model.steps == initial_steps and role_hash('proposer') == incoming_p, 'measurement changes no role')

    # 4. writer rewards and leave-one-out advantages within each image's same-format pair
    for r in lines:
        m = measured.get(r['item'])
        if m is None:
            r.update(reward=R_MALFORMED, q=None)
        elif m['consistent']:  # every rollout finished with the same answer: nothing to teach, no privileged solution made
            r.update(verdict='consistent', q=1., reward=0., label=m['rollouts'][0]['stated'], long_tokens=None, long_finished=None, final=None,
                     rollouts_right=G, rollouts_cut=0)
        else:
            r.update(long_tokens=m['long_tokens'], long_finished=m['long_finished'], label=m['label'], final=m['final'])
            if m['label'] is None:
                r.update(verdict='unverified', q=None, reward=0., rollouts_cut=sum(not x['terminated'] for x in m['rollouts']))
            else:
                right = [x['terminated'] and x['stated'] == m['label'] for x in m['rollouts']]
                q = sum(right) / G
                r.update(verdict='verified', q=q, reward=4 * q * (1 - q), rollouts_right=sum(right),
                         rollouts_cut=sum(not x['terminated'] for x in m['rollouts']))
        earlier = [x for x in lines if x['image'] == r['image'] and x['sample'] < r['sample'] and x['question']]
        r['duplicate'] = bool(r['question']) and any(' '.join(x['question'].lower().split()) == ' '.join(r['question'].lower().split()) for x in earlier)
        r['reward'] -= DUPLICATE_PENALTY * r['duplicate']
    for r in lines:
        others = [x['reward'] for x in lines if x['group'] == r['group'] and x is not r]
        r['advantage'] = r['reward'] - sum(others) / len(others)

    # 5. Solver: one on-policy self-distillation update on the rollouts of verified questions not yet always right
    samples, gate = [], bd.get('gate', 'all')
    for r in lines:
        m = measured.get(r['item'])
        if gate == 'all' and r['verdict'] == 'verified' and r['q'] < 1:
            for g, x in enumerate(m['rollouts']):
                samples.append(dict(n=len(samples), item=r['item'], sample=g, image_id=r['image_id'], format=r['format'], prompt=m['prompt'],
                                    teacher_prompt=TEACHER_PROMPT.format(solution=m['solution'], prompt=m['prompt']),
                                    token_ids=x['token_ids'], token_logprobs=x['token_logprobs'], terminated=x['terminated'],
                                    right=bool(x['terminated'] and x['stated'] == m['label']), teacher='privileged'))
        elif gate == 'cut' and m is not None:
            for g, x in enumerate(m['rollouts']):
                if not x['terminated'] and r['verdict'] != 'verified':
                    continue
                samples.append(dict(n=len(samples), item=r['item'], sample=g, image_id=r['image_id'], format=r['format'], prompt=m['prompt'],
                                    teacher_prompt=m['prompt'] if x['terminated'] else TEACHER_PROMPT.format(solution=m['solution'], prompt=m['prompt']),
                                    token_ids=x['token_ids'], token_logprobs=x['token_logprobs'], terminated=x['terminated'],
                                    right=bool(x['terminated'] and r['label'] is not None and x['stated'] == r['label']),
                                    teacher='anchor' if x['terminated'] else 'privileged'))
    rollouts_all = [dict(format=r['format'], token_ids=x['token_ids'], terminated=x['terminated'],
                         right=r['label'] is not None and x['terminated'] and x['stated'] == r['label'])
                    for r in lines if r['item'] in measured for x in measured[r['item']]['rollouts']]
    rows = []
    if samples:
        model.activate('solver'); model.model.zero_grad(set_to_none=True); norm = len(samples)
        def distil_work():
            out = []
            for x in samples:
                if not mine(dist, x['n']):
                    continue
                guard(); live('solver_backward', window=w, item=x['n'])
                with open_image(x['image_id']) as image:
                    teacher = model.sequence_logits(image, x['teacher_prompt'], x['token_ids'], base=True).detach()
                    student = model.sequence_logits(image, x['prompt'], x['token_ids'], role='solver', grad=True)
                    d = skewed_jsd(student, teacher, alpha, torch)
                    loss = d.mean() / norm
                    replay = torch.log_softmax(student.detach().double(), dim=-1).gather(1, torch.tensor(x['token_ids'], device=student.device)[:, None])[:, 0]
                    loss.backward(); value = float(d.detach().mean()); del loss, student, teacher, d; model.finish_backward()
                residual = max(abs(a - b) for a, b in zip(replay.cpu().tolist(), x['token_logprobs']))
                require(residual < REPLAY_TOLERANCE, 'Solver replay matches its own sampling')
                out.append(dict(n=x['n'], divergence=value, replay_residual=residual))
            return out
        replayed = {x['n']: x for x in gathered(dist, shared(dist, distil_work), key=lambda x: x['n'])}
        require(set(replayed) == {x['n'] for x in samples}, 'every distilled rollout backpropagated once')
        if dist is not None:
            dist.sum_gradients(model, 'solver')
        norm_g = model.step('solver')
        rows = [dict(kind='solver_sample', window=w, item=x['item'], sample=x['sample'], format=x['format'], tokens=len(x['token_ids']),
                     terminated=x['terminated'], right=x['right'], teacher=x['teacher'], **{k: replayed[x['n']][k] for k in ('divergence', 'replay_residual')})
                for x in samples]
        rows.append(dict(kind='solver_step', window=w, update=0, gradient_norm=norm_g, examples=len({x['item'] for x in samples}),
                         samples=len(samples), mean_divergence=sum(r['divergence'] for r in rows) / len(rows), step=dict(model.last_step)))
    else:
        rows = [dict(kind='solver_skip', window=w, update=0, reason='nothing to distil')]
    events.extend(rows)
    committed_solver = role_hash('solver')
    require(role_hash('proposer') == incoming_p, 'Solver update preserves the writer')

    # 6. writer: one REINFORCE step on every line it wrote (learned arm only)
    p_norm = p_step = None
    if learned:
        model.activate('proposer'); model.model.zero_grad(set_to_none=True)
        def proposer_work():
            out = []
            for r in lines:
                if not mine(dist, r['item']):
                    continue
                guard(); live('proposer_backward', window=w, item=r['item'])
                with open_image(r['image_id']) as image:
                    lp = model.sequence_logps(image, r['prompt'], r['token_ids'], role='proposer', grad=True)
                    values = lp.detach().cpu().double().tolist()
                    loss = -(r['advantage'] / len(lines)) * lp.double().sum(); loss.backward(); del loss, lp; model.finish_backward()
                residual = max(abs(a - b) for a, b in zip(values, r['token_logprobs']))
                require(residual < .05, 'writer replay matches its own sampling')
                out.append(dict(item=r['item'], summed_logp=math.fsum(values), replay_residual=residual))
            return out
        replay = {x['item']: x for x in gathered(dist, shared(dist, proposer_work))}
        for r in lines:
            r.update(summed_logp=replay[r['item']]['summed_logp'], replay_residual=replay[r['item']]['replay_residual'])
        if dist is not None:
            dist.sum_gradients(model, 'proposer')
        p_norm = model.step('proposer'); p_step = dict(model.last_step)
    else:
        require(role_hash('proposer') == incoming_p, 'frozen writer')
    require(role_hash('solver') == committed_solver, 'writer step preserves the Solver')
    state['windows'] += 1

    for r in lines:
        events.append(dict(kind='proposal', window=w, **{k: v for k, v in r.items() if k not in ('token_ids', 'token_logprobs', 'prompt')},
                           tokens=len(r['token_ids']), image_rgb_sha256=prepared['images'][r['image_id']]['image_rgb_sha256']))
    calls = {k: model.calls[k] - calls_before[k] for k in model.calls}
    full_states = {role: state_hash(model.capture_role(role)) for role in model.named}
    if dist is not None:
        copies = dist.gather(full_states)
        require(all(c == copies[0] for c in copies), 'every rank holds the identical committed roles and RNG')
        per_rank = dist.gather(calls); calls = {k: sum(c[k] for c in per_rank) for k in calls}
    verdicts = {v: sum(r['verdict'] == v for r in lines) for v in ('verified', 'consistent', 'unverified', 'malformed')}
    events.append(dict(kind='window_complete', window=w, seconds=None, credit='budget_distill', credit_state=dict(state), verdicts=verdicts,
                       mean_reward=sum(r['reward'] for r in lines) / len(lines), solver_updates=model.steps['solver'] - initial_steps['solver'],
                       proposer_gradient_norm=p_norm, proposer_step=p_step, solver_state=committed_solver, proposer_state=role_hash('proposer'),
                       logical_steps=dict(model.steps), calls=calls, world_size=1 if dist is None else dist.world, full_states=full_states,
                       practice=_summary(lines, rollouts_all) | dict(distilled=len(samples), distilled_right=sum(x['right'] for x in samples),
                                                                  anchored=sum(x['teacher'] == 'anchor' for x in samples))))
    return events


# ----------------------------------------------------------------------------- CPU self-check

def self_check():
    """Toy model, two windows per arm: populations, rewards, gating, divergence, role isolation; no GPU."""
    global REPLAY_TOLERANCE
    import torch
    from .curriculum_train import FakeModel, fake_generative_prepared
    assert parse('mc', 'How many cups?\nA. 1\nB. 2\nC. 3\nD. 4') == 'How many cups?\nA. 1\nB. 2\nC. 3\nD. 4'
    assert parse('mc', 'How many cups?\nA) 1\nB) 2\nC) 3') is None and parse('mc', 'How many?\nA. 1\nB. 1\nC. 2\nD. 3') is None
    assert parse('number', 'What is the sum of the two largest values?') and parse('number', 'Count them') is None
    for fmt, text, want in (('mc', 'B', 'B'), ('mc', '**C. 27%**', 'C'), ('mc', 'Looking at it.\nAnswer: D', 'D'), ('mc', 'A small item', None), ('mc', 'A\n\nExplanation: ...', 'A'), ('mc', '(B) four', 'B'),
                            ('mc', 'All of them', None), ('number', '147', '147.0'), ('number', '1,250', '1250.0'),
                            ('number', 'There are 3 rows, so the total is 12 in all, which is the answer.', '12.0'), ('number', 'none', None)):
        assert answer(fmt, text) == want, (fmt, text, answer(fmt, text))
    g = torch.Generator().manual_seed(0)
    for scale in (1., 5., 30.):
        a, b = (scale * torch.randn(200, 11, dtype=torch.float64, generator=g) for _ in range(2))
        d = skewed_jsd(a, b, .8, torch)
        assert d.shape == (200,) and bool((d >= -1e-12).all()) and float(skewed_jsd(a, a, .8, torch).abs().max()) < 1e-12
        assert bool((d <= -(.8 * math.log(.8) + .2 * math.log(.2)) + 1e-9).all())  # bounded by the binary entropy H(alpha)
    a, b = torch.randn(3, 11, dtype=torch.float64, generator=g), torch.randn(3, 11, dtype=torch.float64, generator=g)
    for alpha, kl in ((1e-6, lambda p, q: (q.exp() * (q - p)).sum(-1)), (1 - 1e-6, lambda p, q: (p.exp() * (p - q)).sum(-1))):
        lp, lq = torch.log_softmax(a, -1), torch.log_softmax(b, -1)  # the limits: forward KL(q || p) and reverse KL(p || q)
        assert torch.allclose(skewed_jsd(a, b, alpha, torch) / min(alpha, 1 - alpha), kl(lp, lq), rtol=1e-3)

    class BudgetFake(FakeModel):
        W = ('How many cups are on the table?\nA. 1\nB. 2\nC. 3\nD. 4', 'Which bar is tallest?\nA. red\nB. blue\nC. green\nD. gray',
             'What is the total of the two bars?', 'How many people are there in total?', 'just words', 'Which is bigger?\nA. x\nB. y')
        R = ('B', 'C', 'Looking at the chart, the red bar', '2', '7', '1', 'A')
        def generation(self, image, prompt, max_new_tokens, seed=None, role='solver', base=False):
            require(base == (seed is None and role == 'solver'), 'privileged solutions and final answers come from the base model only')
            type(self).long_calls += max_new_tokens == 2048
            h = int(__import__('hashlib').sha256((str(image) + prompt + str(seed) + str(float(self.named[role][0][1].sum()))).encode()).hexdigest(), 16)
            if role == 'proposer':
                text = self.W[h % len(self.W)]
            elif max_new_tokens == FINAL_TOKENS:
                text = 'B' if 'letter' in prompt else '7'
            elif seed is None:  # privileged long answer: finishes most of the time
                text = 'Reasoning about the image. Answer: B' if 'letter' in prompt else 'So the total is 7.'
                if h % 5 == 0:
                    ids = [ord(c) for c in text]; self.calls['generation'] += 1
                    return dict(text=text, token_ids=ids, token_logprobs=[-.1] * len(ids), terminated=False)
            else:  # rollouts; questions about people are answered the same way every time ('consistent')
                text = '7' if 'people' in prompt else self.R[h % len(self.R)]
            cut = seed is not None and role == 'solver' and h % 6 == 0 and 'people' not in prompt
            ids = [ord(c) for c in text] + ([] if cut else [self.target_eos_id])
            lps = self.sequence_logps(image, prompt, ids, role=role).tolist(); self.activate('solver'); self.calls['generation'] += 1
            return dict(text=text, token_ids=ids, token_logprobs=lps, terminated=not cut)
        def sequence_logits(self, image, prompt, ids, role='solver', grad=False, base=False):
            require(not (base and grad) and not (base and self.graph_live), 'teacher outside graphs')
            V = self.target_eos_id + 1; f = self._features(prompt, ids)  # every toy token id is a column
            with torch.set_grad_enabled(grad):
                w = torch.stack([p for p in self.base]) if base else torch.stack([p for _, p in self.named[role]])
                logits = torch.cat([f @ w.T, torch.zeros(len(ids), V - 2, dtype=torch.float64)], dim=1)
            if not base:
                self.activate(role)
            self.calls['sequence'] += 1; self.graph_live = bool(grad)
            return logits

    BudgetFake.long_calls = 0
    import contextlib
    checked, seen = 0, set()
    kinds = set()
    for proposer, gate in (('generative_learned', 'all'), ('generative_frozen', 'all'), ('generative_frozen', 'cut')):
        arm = dict(name='b', proposer=proposer, credit='learnability_alignment', targets='evidence', objective='set', anchor_weight=0.,
                   anchors_per_update=0, probe_mode='pool', seeds=[3])
        prepared = fake_generative_prepared(arm); model = BudgetFake(); state = dict(rms2=0., windows=0)
        prepared['cfg']['budget_distill'] = dict(samples=4, long_tokens=2048, alpha=.8) | ({'gate': gate} if gate == 'cut' else {})
        open_image = lambda identity: contextlib.nullcontext(identity)
        strict, REPLAY_TOLERANCE = REPLAY_TOLERANCE, math.inf  # the toy logits cannot reproduce the toy sampler's log-probabilities
        try:
            for w in range(2):
                before_p = state_hash(model.capture_role('proposer', include_rng=False))
                before_s = state_hash(model.capture_role('solver', include_rng=False))
                events = collect_budget_window(model, prepared, w, open_image, lambda: None, lambda *a, **k: None, state, None, None)
                done = [e for e in events if e['kind'] == 'window_complete'][0]; props = [e for e in events if e['kind'] == 'proposal']
                assert len(props) == 16 and sum(done['verdicts'].values()) == 16
                for e in props:
                    seen.add(e['verdict'])
                    assert (e['verdict'] in ('verified', 'consistent')) == (e['q'] is not None)
                    assert (e['long_tokens'] is not None) == (e['verdict'] in ('verified', 'unverified')) if e['verdict'] != 'malformed' else True
                    assert e['verdict'] != 'malformed' or e['reward'] <= R_MALFORMED
                    assert e['verdict'] != 'verified' or abs(e['reward'] + DUPLICATE_PENALTY * e['duplicate'] - 4 * e['q'] * (1 - e['q'])) < 1e-12
                for g in {e['group'] for e in props}:
                    assert abs(sum(e['advantage'] for e in props if e['group'] == g)) < 1e-12  # pair leave-one-out sums to zero
                steps = [e for e in events if e['kind'] == 'solver_step']
                ss = [e for e in events if e['kind'] == 'solver_sample']
                if gate == 'all':
                    assert {e['item'] for e in ss} == {e['item'] for e in props if e['verdict'] == 'verified' and e['q'] < 1}
                    assert all(e['teacher'] == 'privileged' for e in ss)
                else:  # every finished rollout anchored to the base; cut rollouts distilled only when the question has a label
                    verdict = {e['item']: e for e in props}
                    assert all((e['teacher'] == 'anchor') == e['terminated'] for e in ss)
                    assert all(verdict[e['item']]['verdict'] == 'verified' for e in ss if not e['terminated'])
                    for e in props:
                        if e['verdict'] == 'malformed':
                            continue
                        mine_ = [x for x in ss if x['item'] == e['item']]
                        assert sum(x['teacher'] == 'privileged' for x in mine_) == (e['rollouts_cut'] if e['verdict'] == 'verified' else 0)
                        assert sum(x['teacher'] == 'anchor' for x in mine_) == 4 - e['rollouts_cut'], (e['verdict'], e['rollouts_cut'])
                    assert done['practice']['anchored'] == sum(e['teacher'] == 'anchor' for e in ss)
                    kinds |= {e['teacher'] for e in ss}
                assert (state_hash(model.capture_role('solver', include_rng=False)) != before_s) == bool(steps)
                assert (state_hash(model.capture_role('proposer', include_rng=False)) != before_p) == (proposer == 'generative_learned')
                checked += 1
        finally:
            REPLAY_TOLERANCE = strict
    assert seen == {'verified', 'consistent', 'unverified', 'malformed'} and BudgetFake.long_calls > 0, seen
    assert kinds == {'anchor', 'privileged'}, kinds
    return dict(status='PASS', windows_checked=checked, verdicts_seen=sorted(seen))


if __name__ == '__main__':
    print(self_check())
