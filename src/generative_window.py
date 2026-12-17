"""One training window with a generating Proposer (arms generative_learned / generative_frozen).

Per window, four teaching images (no menus, no compiled questions):
 1. Probe gradient: the Solver's set-loss gradient on the window's 64 probes (as the alignment credit).
 2. The Proposer sees ONLY the image and question_grammar.prompt(vocab); it writes K lines per image
    (temperature 1, seeded). It never sees component facts.
 3. The program verifies each line against the image's frozen-component facts (question_grammar.verify):
    valid (question + supported answers) | unsupported | malformed.
 4. For each valid question: p = the current Solver's probability of the supported set (exp of the set log-mass),
    and cos = cosine of the question's set-loss gradient with the probe gradient (measured before any update).
 5. Reward: valid 4p(1-p) * (1 + BETA * clip(cos / prior running RMS(cos), -1, 1)); unsupported R_UNSUPPORTED; malformed
    or unterminated R_MALFORMED; a repeat of an earlier line on the same image loses DUPLICATE_PENALTY.
    4p(1-p) is zero for questions the Solver already answers (p ~ 1) or cannot learn from (p ~ 0); alignment only
    scales it, so an easy question earns ~0 however aligned (smoke 3 Oct: an additive bonus paid easy 'exists' lines).
 6. Advantage: leave-one-out on the individual rewards, with a separate marginal penalty if another line matches.
 7. Solver: two updates; update u teaches, per image, the u-th distinct valid question (cycling); images with no
    valid question are skipped; evidence targets (the supported set), plus anchors if declared.
 8. Proposer (learned only): one REINFORCE step, loss = -sum_n A_n * log pi(line_n | image, prompt) / N.
The frozen arm runs steps 1-7 identically (its rewards are recorded) and never updates the Proposer.

Options (config keys; absent = the behaviour above):
  assigned_families  each image's K lines come in two pairs, each pair asked (in the prompt) for one question type
                     drawn from the types that apply to the image's source pool (question_grammar.KIND_FAMILIES); a line
                     in another type is 'off_type' (reward R_MALFORMED, never taught); the leave-one-out baseline is the
                     other line of the same pair. Without it the writer drifts to the safest type (>70% 'exists').
  anchor_source='reasoned'  the anchors are the base Solver's own step-by-step solutions to program-verified questions
                     on teaching images, kept only when their final answer is the supported one (curriculum_train
                     reasoned targets), trained on the plain question prompt instead of the short-answer Solver prompt.
  near_miss=c        an unsupported line earns R_UNSUPPORTED + c * question_grammar.near_miss (0 <= c < .5, so every
                     unsupported reward stays below 0 <= every valid reward): how close it came to a verifiable line,
                     read from the same facts. Without it, a pair whose two lines both fail gets zero advantage, so a
                     writer that stops producing a verifiable type (v3: text from window ~300) gets no signal back.
  type_baseline      (with assigned_families) the leave-one-out baseline is every other line of the same assigned type in
                     the window, from all images, instead of the pair mate: in v3, 56% of pairs where both lines failed
                     were the same line twice, which no within-pair comparison can rank. The baseline never includes the
                     line itself and uses rewards before the duplicate penalty; a type written by one pair only falls
                     back to the pair.
  multi_step         the grammar also has the multi-step types of src/question_grammar.py (count difference, count side,
                     chart diff), offered in the writing prompt and, with assigned_families, assigned like the others.
  solver_rl={samples G, kl beta, tokens T, multi_tokens T2}  step 7 practises instead of imitating: for each taught
                     question the Solver samples G answers of its own (temperature 1) to the question with the usual
                     short-answer instruction (question_grammar.solver_question), within T tokens (T2 for multi-step
                     questions); reward 1 when the answer is complete and states the supported answer
                     (question_grammar.solver_correct), else 0; advantage = reward - mean of its G samples; loss
                     -sum_n A_n log pi(answer_n) + beta * sum_n KL_k3(pi || base) over answer tokens, divided by (questions x G).
                     The base is the model with every adapter disabled. No answer target is imitated and no anchor is
                     used, so the Solver keeps its own way of answering and is moved only towards answers that are right.
  hard_types         (with multi_step) the grammar also has the harder chart types (question_grammar multi=2: chart mean,
                     second, above, gap), chosen by the hardness probe of 15 Oct 2026.
  sampled_learnability  (with solver_rl) step 4 also samples G answers of the current Solver to every valid question,
                     exactly as practice does (same prompt, budget, correctness check), and the learnability term uses
                     p = (right answers) / G instead of the set probability: v5's writer was paid by the teacher-forced
                     probability of the exact answer text, and its questions were answered right ~98% of the time when
                     sampled. Step 7 then practises, per image, the valid questions in order of this learnability
                     (most mixed first), so the questions the Solver can still learn from are practised first.
  open_questions={tokens T3}  (with assigned_families, solver_rl, sampled_learnability) v7: on every image the second pair is
                     assigned the open type 'ask | QUESTION' (question_grammar.verify_open; the first pair keeps one grammar type).
                     An open question has no verified answer. In step 4 the Solver answers it G times with "think briefly, then
                     'Answer: ...'" (question_grammar.open_question) within T3 tokens; the strict majority of those answers
                     (question_grammar.consensus, > G/2 the same) is its pseudo-answer, and q = that count / G (0 without a
                     majority) gives the writer learnability 4q(1-q), with no alignment term (no answer set, no gradient). Step 7
                     practises open questions that have a pseudo-answer like verified ones, with G new samples (same prompt and
                     budget) rewarded 1 when complete and stating the pseudo-answer. The writer writes up to 64 tokens. The 15 Oct
                     analysis: the Solver answered ~96-98% of verified questions right (no signal), and grammar questions teach
                     perception only; EvoLMM's open questions on the same Solver were mixed 30-37% of the time with a majority.
"""
import math
import random
from collections import Counter, defaultdict

from . import natural_train as nt, question_grammar as qg, verified_train as vt
from .curriculum_train import (address_seed, backward_sequence, flatten_gradient, gathered, mine, reasoned_anchors, require,
                               shared, state_hash, window_anchors, window_probes, with_rng)

K, MAX_TOKENS = 4, 48
BETA, R_UNSUPPORTED, R_MALFORMED, DUPLICATE_PENALTY = .5, -.5, -1., .25


def _assign_proposer_credit(lines, type_baseline):
    """Credit the individual reward and the change in total duplicates if a line is removed."""
    def identity(line):
        return line['image'], ('key', line['key']) if line['key'] else ('text', line['text'])

    counts = Counter(identity(line) for line in lines)
    by_group = defaultdict(list)
    for line in lines:
        group = line['assigned'] if type_baseline else line['group']
        by_group[group].append(line)
    for group in by_group.values():
        # Leave other candidates' rewards independent of the credited action.
        rewards = [line['reward'] for line in group]
        for i, line in enumerate(group):
            baseline = math.fsum(rewards[:i] + rewards[i + 1:]) / (len(group) - 1)
            marginal = DUPLICATE_PENALTY if counts[identity(line)] > 1 else 0.
            line['advantage'] = rewards[i] - baseline - marginal

    seen = set()
    for line in lines:
        key = identity(line)
        line['duplicate'] = key in seen
        line['reward'] -= DUPLICATE_PENALTY * line['duplicate']
        seen.add(key)


def _practice_summary(events):
    rows = [e for e in events if e['kind'] == 'solver_sample']
    groups = {(e['update'], e['item']) for e in rows}
    mixed = sum(len({e['reward'] for e in rows if (e['update'], e['item']) == g}) > 1 for g in groups)
    out = dict(samples=len(rows), questions=len(groups), mean_reward=sum(e['reward'] for e in rows) / len(rows) if rows else None,
               mixed_groups=mixed, truncated=sum(not e['terminated'] for e in rows),
               mean_tokens=sum(e['tokens'] for e in rows) / len(rows) if rows else None)
    opened = {(e['update'], e['item']) for e in rows if e['family'] == 'open'}
    if opened:  # open-question runs only (v7): the same counts for the open questions
        open_rows = [e for e in rows if (e['update'], e['item']) in opened]
        out.update(open_questions=len(opened), open_mixed_groups=sum(len({e['reward'] for e in open_rows if (e['update'], e['item']) == g}) > 1 for g in opened),
                   open_mean_reward=sum(e['reward'] for e in open_rows) / len(open_rows), open_truncated=sum(not e['terminated'] for e in open_rows),
                   open_mean_tokens=sum(e['tokens'] for e in open_rows) / len(open_rows))
    return out


def collect_generative_window(model, prepared, w, open_image, guard, live, state, bound, anchor_targets, dist=None):
    cfg, worker, tasks, images = (prepared[k] for k in ('cfg', 'worker', 'tasks', 'images'))
    seed, learned = worker['seed'], worker['proposer'] == 'generative_learned'
    tolerance, vocab = cfg['score_replay_tolerance'], prepared['vocabulary']; calls_before = dict(model.calls)
    assigned, near = bool(cfg.get('assigned_families')), float(cfg.get('near_miss', 0.))
    type_baseline, multi, rl = bool(cfg.get('type_baseline')), bool(cfg.get('multi_step')), cfg.get('solver_rl')
    multi = 2 if multi and cfg.get('hard_types') else multi  # grammar level: False, True (multi-step), 2 (+ harder chart types)
    sampled = bool(cfg.get('sampled_learnability')); kinds_of = qg.kind_families(multi)
    opened = cfg.get('open_questions'); writer_tokens = 64 if opened else MAX_TOKENS
    def role_hash(role):
        return state_hash(model.capture_role(role, include_rng=False))
    incoming = model.capture_role('solver'); incoming_hash = state_hash(incoming); incoming_p = role_hash('proposer')
    initial_steps = dict(model.steps); probes = window_probes(prepared, w)
    contexts = prepared['schedules']['contexts'][w % len(prepared['schedules']['contexts'])]
    events = [dict(kind='window_start', window=w, solver_state=incoming_hash, proposer_state=incoming_p, contexts=contexts,
                   probes=probes, logical_steps=initial_steps, credit_state=dict(state))]

    # 1. probe gradient
    model.activate('solver'); model.model.zero_grad(set_to_none=True)
    def probe_work():
        for item, a in enumerate(probes):
            if mine(dist, item):
                guard(); live('probe_gradient', window=w, item=item)
                with open_image(a['image_id']) as image:
                    bound['backward_answers'](model, image, tasks[a['image_id'], a['task_id']], 'set', 0, 1. / len(probes), tolerance, guard)
        return []
    shared(dist, probe_work)
    if dist is not None:
        dist.sum_gradients(model, 'solver')
    g_probe = flatten_gradient(model, 'solver'); model.model.zero_grad(set_to_none=True)
    probe_norm = float(g_probe.norm())

    # 2. the Proposer writes K lines per image, from the image alone
    def write_work():
        rows = []
        for item, context in enumerate(contexts):
            types = [None, None]
            if assigned:
                kinds = kinds_of[images[context['image_id']]['facts']['kind']]
                rng = random.Random(address_seed(seed, 'generative', 'families', w, item))
                types = [rng.choice(kinds), 'ask'] if opened else rng.sample(kinds, 2) if len(kinds) >= 2 else [kinds[0]] * 2
            for k in range(K):
                n = item * K + k
                if not mine(dist, n):
                    continue
                guard(); live('proposer_generation', window=w, item=item, sample=k)
                family = types[k * 2 // K]
                prompt = qg.prompt(vocab, family, multi, opened=bool(opened), kind=images[context['image_id']]['facts']['kind'])
                with open_image(context['image_id']) as image:
                    raw = with_rng(model, lambda: model.generation(image, prompt, writer_tokens, seed=address_seed(seed, 'generative', w, item, k), role='proposer'))
                rows.append(dict(item=n, image=item, sample=k, image_id=context['image_id'], assigned=family, prompt=prompt,
                                 group=item * 2 + k * 2 // K if assigned else item, text=raw['text'], token_ids=raw['token_ids'],
                                 token_logprobs=raw.get('token_logprobs'), terminated=bool(raw['terminated'])))
        return rows
    lines = gathered(dist, shared(dist, write_work))
    require([r['item'] for r in lines] == list(range(len(contexts) * K)), 'complete proposal population')

    # 3. the program verifies each line (deterministic, identical on every rank)
    formats = cfg.get('question_formats', ['open'])
    for r in lines:
        facts = images[r['image_id']]['facts']
        if not r['terminated']:
            verdict, spec, task = 'malformed', None, None
        elif opened and qg.parse_open(r['text']):  # an open question: checked for form only
            verdict, spec, task = qg.verify_open(r['text'])
        else:
            verdict, spec, task = qg.verify(r['text'], facts, vocab, multi)
        if r['assigned'] and spec is not None and qg.head(spec) != r['assigned']:
            verdict, task = 'off_type', None
        if task is not None and task['family'] != 'open':  # show the verified question in one declared format (open / multiple choice / yes-no)
            rng = random.Random(address_seed(seed, 'generative', 'format', w, r['item']))
            task = qg.render(task, facts, rng.choice(formats), rng)
        r.update(verdict=verdict, spec=spec, task=task, key=qg.key(spec) if spec else None,
                 near=qg.near_miss(spec, facts) if near and verdict == 'unsupported' else None)
    valid = [r for r in lines if r['verdict'] == 'valid']; asked = [r for r in lines if r['verdict'] == 'open']

    # 4. Solver probability and gradient alignment of every valid question (before any update); open questions: consensus
    def measure_work():
        out = []
        for j, r in enumerate(valid + asked):
            if not mine(dist, j):
                continue
            guard(); live('question_measure', window=w, item=r['item'])
            task = dict(r['task'], image_id=r['image_id']); right = None
            if r['verdict'] == 'open':  # G answers of the current Solver; their strict majority is the pseudo-answer
                prompt = qg.open_question(r['task']); answers = []
                with open_image(r['image_id']) as image:
                    for g in range(rl['samples']):
                        raw = with_rng(model, lambda: model.generation(image, prompt, opened['tokens'], seed=address_seed(seed, 'writer_sample', w, r['item'], g), role='solver'))
                        answers.append(qg.open_answer(raw['text']) if raw['terminated'] else None)
                agreed, count = qg.consensus(answers, rl['samples'])
                out.append(dict(item=r['item'], p=None, right=count, consensus=agreed, answers=answers, cos=None))
                continue
            with open_image(r['image_id']) as image:
                if sampled:  # the current Solver's own answers, exactly as practice samples them
                    prompt = qg.solver_question(r['task']); budget = rl['multi_tokens'] if r['task']['family'] in qg.MULTI_STEP else rl['tokens']
                    right = 0
                    for g in range(rl['samples']):
                        raw = with_rng(model, lambda: model.generation(image, prompt, budget, seed=address_seed(seed, 'writer_sample', w, r['item'], g), role='solver'))
                        right += bool(raw['terminated']) and qg.solver_correct(r['task'], raw['text'])
                score = bound['set_score'](model, image, task, tolerance, guard)['score']
                model.activate('solver'); model.model.zero_grad(set_to_none=True)
                bound['backward_answers'](model, image, task, 'set', 0, 1., tolerance, guard)
            g = flatten_gradient(model, 'solver'); model.model.zero_grad(set_to_none=True)
            denominator = float(g.norm()) * probe_norm
            out.append(dict(item=r['item'], p=math.exp(min(score, 0.)), right=right, cos=float(g.dot(g_probe)) / denominator if denominator > 0 else 0.))
        return out
    measured = {m['item']: m for m in gathered(dist, shared(dist, measure_work))}
    require(set(measured) == {r['item'] for r in valid + asked}, 'every valid and open question measured')
    require(model.steps == initial_steps and role_hash('solver') == state_hash({k: v for k, v in incoming.items() if k != 'rng'}),
            'measurement leaves the Solver unchanged')
    model.restore_role(incoming)

    # 5-6. rewards and leave-one-out advantages
    cosines = [m['cos'] for m in measured.values() if m['cos'] is not None]
    scale = max(math.sqrt(state['rms2']), cfg['credit_floor'])
    for r in lines:
        m = measured.get(r['item'])
        if m and r['verdict'] == 'open':  # q = majority share (0 without a strict majority); no alignment term
            q = m['right'] / rl['samples'] if m['consensus'] is not None else 0.
            r.update(p=q, consensus=m['consensus'], sampled_right=m['right'], sampled_answers=m['answers'], cos=None,
                     learnability=4 * q * (1 - q), alignment=0., reward=4 * q * (1 - q))
        elif m:
            p = m['right'] / rl['samples'] if sampled else m['p']
            learnability = 4 * p * (1 - p); align = max(-1., min(1., m['cos'] / scale))
            r.update(p=p, cos=m['cos'], learnability=learnability, alignment=align, reward=learnability * (1 + BETA * align),
                     **(dict(p_set=m['p'], sampled_right=m['right']) if sampled else {}))
        else:
            r['reward'] = R_UNSUPPORTED + near * (r['near'] or 0.) if r['verdict'] == 'unsupported' else R_MALFORMED  # malformed or off_type
    _assign_proposer_credit(lines, type_baseline)
    if cosines:
        state['rms2'] = cfg['credit_decay'] * state['rms2'] + (1 - cfg['credit_decay']) * sum(c * c for c in cosines) / len(cosines)

    # 7. Solver: two updates on the Proposer's valid questions
    def teach(update):
        batch = []
        for item in range(len(contexts)):
            own, seen = [], set()
            for r in lines:
                if r['image'] == item and r['verdict'] == 'valid' and r['key'] not in seen:
                    own.append(r); seen.add(r['key'])
            if own:
                batch.append(own[update % len(own)])
        reasoned = cfg.get('anchor_source') == 'reasoned'
        anchors = reasoned_anchors(prepared, w, update, anchor_targets) if reasoned else window_anchors(prepared, w, update)
        if not batch:
            return [dict(kind='solver_skip', window=w, update=update, reason='no valid question in the window')]
        model.activate('solver'); model.model.zero_grad(set_to_none=True)
        def work():
            rows = []
            for item, r in enumerate(batch):
                if not mine(dist, item):
                    continue
                guard(); live('solver_backward', window=w, update=update, item=item)
                task = dict(r['task'], image_id=r['image_id'])
                answer = random.Random(address_seed(seed, 'generative', 'target', w, update, item)).randrange(len(task['answers']))
                with open_image(r['image_id']) as image:
                    info = bound['backward_answers'](model, image, task, worker['objective'], answer, .25, tolerance, guard)
                rows.append(dict(kind='solver_example', window=w, update=update, item=item, image_id=r['image_id'], task_id=task['task_id'],
                                 family=task['family'], question=task['question'], **info))
            for item, anchor in enumerate(anchors):
                if mine(dist, len(batch) + item):
                    with open_image(anchor['image_id']) as image:
                        if reasoned:
                            info = backward_sequence(model, image, anchor['prompt'], anchor['ids'], worker['anchor_weight'] / len(anchors), guard)
                        else:
                            info = backward_sequence(model, image, vt.solver_prompt(anchor['prompt']), anchor_targets[anchor['image_id']],
                                                     worker['anchor_weight'] / len(anchors), guard)
                    rows.append(dict(kind='anchor_example', window=w, update=update, item=item, image_id=anchor['image_id'],
                                     **(dict(family=anchor['family'], key=anchor['key']) if reasoned else {}), **info))
            return rows
        rows = gathered(dist, shared(dist, work), key=lambda r: (r['kind'], r['item']))
        if dist is not None:
            dist.sum_gradients(model, 'solver')
        norm = model.step('solver')
        return rows + [dict(kind='solver_step', window=w, update=update, gradient_norm=norm, examples=len(batch), step=dict(model.last_step))]
    def practise(update):
        """Step 7 with solver_rl: the Solver samples its own answers to each taught question and is moved towards the right ones."""
        batch = []
        for item in range(len(contexts)):
            own, seen = [], set()
            for r in lines:
                if r['image'] == item and (r['verdict'] == 'valid' or r['verdict'] == 'open' and r['consensus'] is not None) and r['key'] not in seen:
                    own.append(r); seen.add(r['key'])
            if sampled:  # most mixed first (stable: ties keep the writing order)
                own.sort(key=lambda r: -r['learnability'])
            if own:
                batch.append(own[update % len(own)])
        if not batch:
            return [dict(kind='solver_skip', window=w, update=update, reason='no valid question in the window')]
        G, beta = rl['samples'], rl['kl']; norm = len(batch) * G
        def sample_work():
            rows = []
            for item, r in enumerate(batch):
                task = r['task']; is_open = task['family'] == 'open'
                prompt = qg.open_question(task) if is_open else qg.solver_question(task)
                budget = opened['tokens'] if is_open else rl['multi_tokens'] if task['family'] in qg.MULTI_STEP else rl['tokens']
                for g in range(G):
                    n = item * G + g
                    if not mine(dist, n):
                        continue
                    guard(); live('solver_sample', window=w, update=update, item=item, sample=g)
                    with open_image(r['image_id']) as image:
                        raw = with_rng(model, lambda: model.generation(image, prompt, budget, seed=address_seed(seed, 'solver_rl', w, update, item, g), role='solver'))
                    complete = bool(raw['terminated'])
                    rows.append(dict(n=n, item=item, sample=g, image_id=r['image_id'], prompt=prompt, budget=budget, token_ids=raw['token_ids'],
                                     token_logprobs=raw.get('token_logprobs'), text=raw['text'], terminated=complete,
                                     reward=float(complete and (qg.open_answer(raw['text']) == r['consensus'] if is_open else qg.solver_correct(task, raw['text'])))))
            return rows
        samples = gathered(dist, shared(dist, sample_work), key=lambda x: x['n'])
        require([x['n'] for x in samples] == list(range(norm)), 'complete Solver sample population')
        for item in range(len(batch)):
            group = samples[item * G:(item + 1) * G]; mean = sum(x['reward'] for x in group) / G
            for x in group:
                x['advantage'] = x['reward'] - mean
        active = [x for x in samples if beta > 0 or x['advantage'] != 0]
        rows = [dict(kind='solver_sample', window=w, update=update, item=x['item'], sample=x['sample'], image_id=x['image_id'],
                     task_id=batch[x['item']]['task']['task_id'], family=batch[x['item']]['task']['family'], format=batch[x['item']]['task']['format'],
                     question=batch[x['item']]['task']['question'], budget=x['budget'], tokens=len(x['token_ids']), terminated=x['terminated'],
                     reward=x['reward'], advantage=x['advantage'], text=x['text'][:300]) for x in samples]
        if not active:  # every group all right or all wrong and no KL term: no gradient, no step
            return rows + [dict(kind='solver_skip', window=w, update=update, reason='no mixed group')]
        model.activate('solver'); model.model.zero_grad(set_to_none=True)
        def work():
            out = []
            for x in active:
                if not mine(dist, x['n']):
                    continue
                guard(); live('solver_backward', window=w, update=update, item=x['n'])
                with open_image(x['image_id']) as image:
                    ref = model.reference_logps(image, x['prompt'], x['token_ids']).detach().double() if beta > 0 else None
                    lp = model.sequence_logps(image, x['prompt'], x['token_ids'], role='solver', grad=True)
                    values = lp.detach().cpu().double().tolist()
                    loss = -(x['advantage'] / norm) * lp.double().sum()
                    kl = None
                    if beta > 0:
                        if model.steps['solver'] == 0:  # untouched (zero) adapters: the disabled-adapter base is the Solver itself
                            require(float((ref - lp.detach().double()).abs().max()) < 1e-4, 'base reference equals the untouched Solver')
                        d = ref - lp.double(); k3 = model.torch.exp(d) - d - 1
                        loss = loss + (beta / norm) * k3.sum(); kl = float(k3.detach().sum())
                    loss.backward(); del loss, lp; model.finish_backward()
                recorded = x['token_logprobs']
                residual = max(abs(a - b) for a, b in zip(values, recorded)) if recorded else None
                require(residual is None or residual < .05, 'Solver replay matches its own sampling')
                out.append(dict(n=x['n'], summed_logp=math.fsum(values), kl=kl, replay_residual=residual))
            return out
        replay = {x['n']: x for x in gathered(dist, shared(dist, work), key=lambda x: x['n'])}
        require(set(replay) == {x['n'] for x in active}, 'every active sample backpropagated once')
        for row in rows:
            n = row['item'] * G + row['sample']
            if n in replay:
                row.update(summed_logp=replay[n]['summed_logp'], kl=replay[n]['kl'], replay_residual=replay[n]['replay_residual'])
        if dist is not None:
            dist.sum_gradients(model, 'solver')
        norm_g = model.step('solver')
        return rows + [dict(kind='solver_step', window=w, update=update, gradient_norm=norm_g, examples=len(batch), samples=len(samples),
                            active=len(active), step=dict(model.last_step))]
    for update in range(2):
        events.extend(practise(update) if rl else teach(update))
    committed_solver = role_hash('solver')
    require(role_hash('proposer') == incoming_p, 'Solver updates preserve the Proposer')

    # 8. Proposer: one REINFORCE step on every line it wrote
    p_norm = p_step = None
    if learned:
        model.activate('proposer'); model.model.zero_grad(set_to_none=True)
        def proposer_work():
            rows = []
            for r in lines:
                if not mine(dist, r['item']):
                    continue
                guard(); live('proposer_backward', window=w, item=r['item'])
                with open_image(r['image_id']) as image:
                    lp = model.sequence_logps(image, r['prompt'], r['token_ids'], role='proposer', grad=True)
                    values = lp.detach().cpu().double().tolist()
                    loss = -(r['advantage'] / len(lines)) * lp.double().sum(); loss.backward(); del loss, lp; model.finish_backward()
                recorded = r['token_logprobs']
                residual = max(abs(a - b) for a, b in zip(values, recorded)) if recorded else None
                require(residual is None or residual < .05, 'proposer replay matches its own sampling')
                rows.append(dict(item=r['item'], summed_logp=math.fsum(values), replay_residual=residual))
            return rows
        replay = {x['item']: x for x in gathered(dist, shared(dist, proposer_work))}
        for r in lines:
            r.update(summed_logp=replay[r['item']]['summed_logp'], replay_residual=replay[r['item']]['replay_residual'])
        if dist is not None:
            dist.sum_gradients(model, 'proposer')
        p_norm = model.step('proposer'); p_step = dict(model.last_step)
    else:
        require(role_hash('proposer') == incoming_p, 'frozen generating Proposer')
    require(role_hash('solver') == committed_solver, 'Proposer step preserves the Solver')
    state['windows'] += 1

    for r in lines:
        task = r.pop('task')
        events.append(dict(kind='proposal', window=w, **{k: v for k, v in r.items() if k not in ('token_ids', 'token_logprobs', 'prompt')},
                           question=task['question'] if task else None, answers=task['answers'] if task else None,
                           family=task['family'] if task else None, format=task['format'] if task else None, tokens=len(r['token_ids']),
                           image_rgb_sha256=images[r['image_id']]['image_rgb_sha256']))
    calls = {k: model.calls[k] - calls_before[k] for k in model.calls}
    full_states = {role: state_hash(model.capture_role(role)) for role in model.named}
    if dist is not None:
        copies = dist.gather(full_states)
        require(all(c == copies[0] for c in copies), 'every rank holds the identical committed roles and RNG')
        per_rank = dist.gather(calls); calls = {k: sum(c[k] for c in per_rank) for k in calls}
    verdicts = {v: sum(r['verdict'] == v for r in lines) for v in ('valid', 'unsupported', 'malformed') + (('off_type',) if assigned else ()) + (('open',) if opened else ())}
    events.append(dict(kind='window_complete', window=w, seconds=None, credit='learnability_alignment', credit_state=dict(state),
                       credit_scale=scale, verdicts=verdicts, mean_reward=sum(r['reward'] for r in lines) / len(lines),
                       distinct_valid=len({r['key'] for r in valid}), solver_updates=model.steps['solver'] - initial_steps['solver'],
                       proposer_gradient_norm=p_norm, proposer_step=p_step, solver_state=committed_solver, proposer_state=role_hash('proposer'),
                       logical_steps=dict(model.steps), calls=calls, world_size=1 if dist is None else dist.world, full_states=full_states,
                       probe_gradient_norm=probe_norm, **(dict(practice=_practice_summary(events)) if rl else {})))
    return events
