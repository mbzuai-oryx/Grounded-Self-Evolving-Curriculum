"""Curriculum v2 study: Proposer arms, credits, targets and pools on the paired-window loop.

One serial fit per worker.  The window structure of the released method is kept
(two sampled batches, two Solver updates per branch, 64 probes, fair-coin commit)
and each arm changes one named thing, so that the reviewers' questions have a
matched control:

  proposer  learned | frozen | uniform     uniform draws menu items with equal probability
  credit    paired | paired_normalized | paired_sign | alignment
            paired            +-Delta/2 on the sampled question log-odds (released credit)
            paired_normalized Delta divided by a running RMS of past Delta (scale-free step)
            paired_sign       +-1/2 by the sign of Delta
            alignment         cosine of the batch gradient with the probe-loss gradient,
                              measured before the updates; both batches are then committed
  targets   evidence | self_greedy | majority
            self_greedy   the base Solver's own greedy answer to the same question (format-only control)
            majority      the majority of five answers sampled from the CURRENT Solver, regenerated
                          every window (matched agreement loop)
            entropy credit (EvoLMM-matched): Gaussian band-pass on the entropy of those five samples,
                          applied to the full menu log-probability of the selected question
  anchors   weight > 0 mixes the base Solver's own one-sentence descriptions of unrelated
            photographs into every update (label-free drift control)
            anchor_source='reasoned' (generating arms): the anchors are instead the base Solver's own step-by-step
            solutions to program-verified questions on teaching images, kept only when the final answer is the
            supported one (reasoned_per_family candidates per question family), against short-answer drift
            near_miss=c (generating arms): unsupported lines earn partial credit for how close they came to a
            verifiable line; type_baseline: the writer's baseline is every other line of the same assigned type in
            the window (src/generative_window.py)
            multi_step: the grammar also has multi-step types; solver_rl: the Solver practises on its own sampled
            answers with a verified reward instead of imitating the supported answer (src/generative_window.py)
            hard_types (with multi_step): also the harder chart types; sampled_learnability (with solver_rl): the
            writer's learnability uses the Solver's sampled right-answer rate, and practice takes the most mixed first
            open_questions={tokens} (v7; with assigned_families, solver_rl, sampled_learnability): each image's second pair
            writes open questions in its own words, answered by the Solver's sampled majority (src/generative_window.py)
  probes    fixed | pool                    pool draws 64 of the probe pool per window
  generative_learned | generative_frozen (credit learnability_alignment): the Proposer WRITES questions from the
            image alone in the grammar of src/question_grammar.py; a program verifies them against frozen-component
            facts; see src/generative_window.py. Banks for these arms have mode 'generative' (no menus).

The pinned numerical functions of src/natural_train.py are reused unchanged
(bound to each backbone's token ids exactly as src/multibackbone_model.py does).
No benchmark answer enters any target, prompt or credit.

Usage:
    python3 -m src.curriculum_train --self-check
    python3 -m src.curriculum_train <project> <root> --index <i> [--stop-window n]
                                    [--resume-checkpoint p --resume-sha256 h]
"""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
import math
import os
import random
import re
import time
import traceback
from pathlib import Path

from . import natural_train as nt, verified_train as vt

STUDY = 'natural-curriculum-v2-20260928-001'
SCHEMA = 'natural-curriculum-v2-v1'
CHECKPOINT_SCHEMA = 'natural-curriculum-v2-checkpoint-v1'
BANK_SCHEMA = 'natural-curriculum-bank-v1'
PROPOSERS = ('learned', 'frozen', 'uniform', 'generative_learned', 'generative_frozen')
CREDITS = ('paired', 'paired_normalized', 'paired_sign', 'alignment', 'entropy', 'learnability_alignment')
TARGETS = ('evidence', 'self_greedy', 'majority')
PROBE_MODES = ('fixed', 'pool')
ANCHOR_PROMPT = 'Describe the main objects in this image in one sentence.'
REASON_PROMPT = 'Describe this image in detail, then reason step by step about what is happening in it.'
ANCHOR_TOKENS = {ANCHOR_PROMPT: 64, REASON_PROMPT: 320}
REASONED_TOKENS = 384
REASONED_FAMILIES = ('absence', 'count', 'depth', 'relation', 'ocr_rel', 'chart')
require, sha, state_hash, address_seed = vt.require, vt.sha, vt.state_hash, vt.address_seed


def read(path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- configuration

def validate_arm(arm):
    require(set(arm) == {'name', 'proposer', 'credit', 'targets', 'objective', 'anchor_weight', 'anchors_per_update',
                         'probe_mode', 'seeds'}, 'complete arm declaration')
    require(isinstance(arm['name'], str) and arm['name'] and arm['proposer'] in PROPOSERS and arm['credit'] in CREDITS
            and arm['targets'] in TARGETS and arm['objective'] in nt.OBJECTIVES and arm['probe_mode'] in PROBE_MODES
            and type(arm['anchor_weight']) in (int, float) and 0 <= arm['anchor_weight'] <= 1
            and type(arm['anchors_per_update']) is int and 0 <= arm['anchors_per_update'] <= 4
            and (arm['anchors_per_update'] > 0) == (arm['anchor_weight'] > 0)
            and isinstance(arm['seeds'], list) and arm['seeds'] and all(type(s) is int for s in arm['seeds'])
            and len(set(arm['seeds'])) == len(arm['seeds']), 'bounded arm fields')
    generative = arm['proposer'].startswith('generative')
    require(generative == (arm['credit'] == 'learnability_alignment') and (not generative or arm['targets'] == 'evidence'),
            'generating Proposers use the learnability-alignment reward and evidence targets')
    require(generative or arm['proposer'] == 'learned' or arm['credit'] == 'paired',
            'only the learned Proposer declares a credit; frozen and uniform arms record the paired Delta')
    require(arm['credit'] != 'entropy' or arm['proposer'] == 'learned', 'entropy credit trains the Proposer')


def workers(cfg):
    rows = []
    for arm in cfg['arms']:
        validate_arm(arm)
        for seed in arm['seeds']:
            rows.append(dict({k: v for k, v in arm.items() if k != 'seeds'}, arm=arm['name'], seed=seed))
    require(len({(r['arm'], r['seed']) for r in rows}) == len(rows) and len({a['name'] for a in cfg['arms']}) == len(cfg['arms']),
            'distinct arm names and arm/seed cells')
    return rows


def validate_config(cfg):
    require(cfg['schema'] == SCHEMA and cfg['study'] == STUDY, 'curriculum v2 study')
    require(type(cfg['total_windows']) is int and 1 <= cfg['total_windows'] <= 10000
            and type(cfg['checkpoint_every_windows']) is int and cfg['checkpoint_every_windows'] >= 1
            and isinstance(cfg['checkpoint_windows'], list) and all(type(w) is int and 0 < w <= cfg['total_windows'] for w in cfg['checkpoint_windows'])
            and cfg['total_windows'] in cfg['checkpoint_windows'], 'finite window plan ending on a milestone')
    require(type(cfg['solver_lr']) is float and 0 < cfg['solver_lr'] <= 1e-3 and type(cfg['proposer_lr']) is float
            and 0 < cfg['proposer_lr'] <= 1e-2 and cfg['max_pixels'] == 635904 and cfg['max_solver_tokens'] == 64
            and cfg['score_replay_tolerance'] == 1e-5 and cfg['answer_target_ending'] == 'chat_end'
            and cfg['proposer_policy'] == 'independent_yes_no_v1' and cfg['feedback'] == 'set_event_logmass',
            'bounded role rates and the released native limits')
    require(type(cfg['credit_decay']) is float and 0 < cfg['credit_decay'] < 1 and type(cfg['credit_floor']) is float
            and cfg['credit_floor'] > 0, 'finite credit normalizer')
    require(type(cfg['agreement_samples']) is int and 2 <= cfg['agreement_samples'] <= 8 and type(cfg['entropy_center']) is float
            and type(cfg['entropy_width']) is float and cfg['entropy_width'] > 0, 'declared agreement sampling and entropy band-pass')
    require(cfg['on_nonfinite'] in ('fail', 'rollback_halve_lr') and type(cfg['max_rollbacks']) is int
            and 0 <= cfg['max_rollbacks'] <= 3, 'declared non-finite policy')
    require(type(cfg['runtime_limit_seconds']) is int and 600 <= cfg['runtime_limit_seconds'] <= 172800
            and cfg['distributed_world_size'] in (1, 2, 4, 8, 16), 'serial or data-parallel finite fit')
    require(isinstance(cfg['bank_sha256'], str) and len(cfg['bank_sha256']) == 64
            and isinstance(cfg['scientific_protocol_sha256'], str) and len(cfg['scientific_protocol_sha256']) == 64,
            'pinned bank and protocol')
    from .question_grammar import FORMATS
    require(set(cfg.get('question_formats', ['open'])) <= set(FORMATS) and cfg.get('question_formats', ['open'])
            and cfg.get('lora_mlp_rank', 0) in (0, 8, 16, 32), 'declared question formats and LoRA coverage')
    reasoned = cfg.get('anchor_source', 'describe') == 'reasoned'
    require(cfg.get('assigned_families', False) in (False, True) and cfg.get('anchor_source', 'describe') in ('describe', 'reasoned')
            and (type(cfg.get('reasoned_per_family', 0)) is int and (0 < cfg.get('reasoned_per_family', 0) <= 256) == reasoned)
            and type(cfg.get('near_miss', 0.)) is float and 0 <= cfg.get('near_miss', 0.) < .5
            and cfg.get('type_baseline', False) in (False, True) and (not cfg.get('type_baseline') or cfg.get('assigned_families'))
            and (not (reasoned or cfg.get('assigned_families') or cfg.get('near_miss')) or all(a['proposer'].startswith('generative') for a in cfg['arms'])),
            'declared question-type assignment, anchor source and near-miss credit (generating arms only)')
    rl = cfg.get('solver_rl')
    require(cfg.get('multi_step', False) in (False, True) and (rl is None or (
                isinstance(rl, dict) and set(rl) == {'samples', 'kl', 'tokens', 'multi_tokens'} and type(rl['samples']) is int
                and 2 <= rl['samples'] <= 8 and type(rl['kl']) is float and 0 <= rl['kl'] <= 1 and type(rl['tokens']) is int
                and 16 <= rl['tokens'] <= 512 and type(rl['multi_tokens']) is int and rl['tokens'] <= rl['multi_tokens'] <= 1024))
            and (not (rl or cfg.get('multi_step')) or all(a['proposer'].startswith('generative') for a in cfg['arms']))
            and (not rl or all(a['anchor_weight'] == 0 for a in cfg['arms'])),
            'declared multi-step grammar and Solver practice (generating arms only, no anchors)')
    require(cfg.get('hard_types', False) in (False, True) and (not cfg.get('hard_types') or cfg.get('multi_step'))
            and cfg.get('sampled_learnability', False) in (False, True) and (not cfg.get('sampled_learnability') or rl),
            'declared harder chart types (with multi-step) and sampled learnability (with Solver practice)')
    oq = cfg.get('open_questions')
    require(oq is None or (isinstance(oq, dict) and set(oq) == {'tokens'} and type(oq['tokens']) is int and 64 <= oq['tokens'] <= 1024
                           and cfg.get('assigned_families') and rl and cfg.get('sampled_learnability')),
            'declared open questions (with assigned types, Solver practice and sampled learnability)')
    bd = cfg.get('budget_distill')
    require(bd is None or (isinstance(bd, dict) and set(bd) - {'gate'} == {'samples', 'long_tokens', 'alpha'} and bd.get('gate', 'all') in ('all', 'cut')
                           and type(bd['samples']) is int
                           and 2 <= bd['samples'] <= 8 and type(bd['long_tokens']) is int and 256 <= bd['long_tokens'] <= 4096
                           and type(bd['alpha']) is float and 0 < bd['alpha'] < 1
                           and all(a['proposer'].startswith('generative') and a['anchor_weight'] == 0 for a in cfg['arms'])
                           and not any(cfg.get(k) for k in ('solver_rl', 'open_questions', 'assigned_families', 'multi_step', 'anchor_source', 'near_miss'))),
            'declared budget self-distillation (generating arms, no anchors, none of the grammar-window options)')
    return workers(cfg)


def build_config(project, model, bank_path, arms, *, total_windows, checkpoint_windows, checkpoint_every_windows=8,
                 solver_lr=2e-5, proposer_lr=2e-4, credit_decay=.9, credit_floor=1e-3, on_nonfinite='fail',
                 max_rollbacks=0, runtime_limit_seconds=43200, source_data_root=None, distributed_world_size=1,
                 question_formats=('open',), lora_mlp_rank=0, assigned_families=False, anchor_source='describe', reasoned_per_family=0,
                 near_miss=0., type_baseline=False, multi_step=False, solver_rl=None, hard_types=False, sampled_learnability=False,
                 open_questions=None, budget_distill=None):
    """Pure config builder; a release with GPU authorization is a separate step."""
    bank = read(bank_path)
    require(bank['schema'] == BANK_SCHEMA, 'curriculum bank')
    cfg = dict(schema=SCHEMA, study=STUDY, model=dict(model), arms=list(arms), bank_sha256=sha(Path(bank_path)),
               source_data_root=source_data_root or bank['source_data_root'], solver_lr=float(solver_lr),
               proposer_lr=float(proposer_lr), max_pixels=635904, max_solver_tokens=64, score_replay_tolerance=1e-5,
               answer_target_ending='chat_end', proposer_policy='independent_yes_no_v1', feedback='set_event_logmass',
               total_windows=total_windows, checkpoint_windows=sorted(checkpoint_windows),
               checkpoint_every_windows=checkpoint_every_windows, credit_decay=float(credit_decay),
               credit_floor=float(credit_floor), on_nonfinite=on_nonfinite, max_rollbacks=max_rollbacks,
               agreement_samples=5, entropy_center=.9, entropy_width=.35,
               runtime_limit_seconds=runtime_limit_seconds, distributed_world_size=distributed_world_size,
               scientific_protocol_sha256=sha(Path(project) / 'experiments/curriculum_v2.md'))
    if tuple(question_formats) != ('open',):
        cfg['question_formats'] = list(question_formats)
    if lora_mlp_rank:
        cfg['lora_mlp_rank'] = int(lora_mlp_rank)
    if assigned_families:
        cfg['assigned_families'] = True
    if anchor_source != 'describe':
        cfg['anchor_source'] = anchor_source; cfg['reasoned_per_family'] = int(reasoned_per_family)
    if near_miss:
        cfg['near_miss'] = float(near_miss)
    if type_baseline:
        cfg['type_baseline'] = True
    if multi_step:
        cfg['multi_step'] = True
    if solver_rl:
        cfg['solver_rl'] = dict(solver_rl)
    if hard_types:
        cfg['hard_types'] = True
    if sampled_learnability:
        cfg['sampled_learnability'] = True
    if open_questions:
        cfg['open_questions'] = dict(open_questions)
    if budget_distill:
        cfg['budget_distill'] = dict(budget_distill)
    validate_config(cfg)
    return cfg


# ----------------------------------------------------------------------------- bank and preparation

def validate_generative_bank(bank):
    s = bank['settings']; sched = bank['schedules']; images = {}
    require(s['batch_size'] == 4 and s['updates_per_window'] == 2 and s['probe_size'] == 64, 'released window population')
    for row in bank['images']:
        require(row['image_id'] not in images and row['split'] in ('train', 'probe', 'anchor'), 'unique images in learner splits')
        require(row['split'] != 'train' or (row['facts']['kind'] in ('photo', 'text', 'chart', 'clean', 'paste') and not row['tasks']),
                'teaching images carry component facts, never compiled questions')
        images[row['image_id']] = row
    require(len(sched['contexts']) == s['windows_per_epoch'] and all(len(w) == 4 and all(images[c['image_id']]['split'] == 'train' for c in w)
            for w in sched['contexts']), 'four teaching images per window')
    for key in ('probe_fixed', 'probe_pool'):
        require(len(sched[key]) >= 64 and all(images[a['image_id']]['split'] == 'probe' and a['task_id'] in {t['task_id'] for t in images[a['image_id']]['tasks']}
                                             for a in sched[key]), 'probe addresses on probe photographs')
    require(all(images[a['image_id']]['split'] == 'anchor' and a['prompt'] in ANCHOR_TOKENS for a in bank['anchors']), 'declared anchor prompts')
    return images


def validate_bank(bank):
    if bank.get('mode') == 'generative':
        require(bank['schema'] == BANK_SCHEMA and bank['vocabulary'], 'curriculum bank contract')
        return validate_generative_bank(bank)
    require(bank['schema'] == BANK_SCHEMA and isinstance(bank['vocabulary'], list) and bank['vocabulary'], 'curriculum bank contract')
    s = bank['settings']
    require(s['batch_size'] == 4 and s['updates_per_window'] == 2 and s['probe_size'] == 64
            and type(s['menu_size']) is int and 2 <= s['menu_size'] <= 8, 'released window population with a bounded menu')
    images = {}
    for row in bank['images']:
        require(row['image_id'] not in images and row['split'] in ('train', 'probe', 'anchor'), 'unique images in learner splits')
        ids = [t['task_id'] for t in row['tasks']]
        require(len(set(ids)) == len(ids) and set(row['menu']) <= set(ids) and len(row['menu']) <= s['menu_size'],
                'menu drawn from the image tasks')
        for t in row['tasks']:
            require(isinstance(t['question'], str) and t['question'] and isinstance(t['answers'], list) and t['answers']
                    and len(set(t['answers'])) == len(t['answers']) and all(isinstance(a, str) and a.strip() for a in t['answers'])
                    and t['family'] in bank['families'], 'complete positive answer sets')
        images[row['image_id']] = row
    sched = bank['schedules']
    require(len(sched['contexts']) == bank['settings']['windows_per_epoch'] and all(len(w) == 4 for w in sched['contexts']),
            'four-image windows')
    for w in sched['contexts']:
        for c in w:
            require(c['image_id'] in images and images[c['image_id']]['split'] == 'train'
                    and 2 <= len(c['task_ids']) <= s['menu_size'] and c['task_ids'] == images[c['image_id']]['menu'],
                    'training contexts replay the image menus')
    for key, minimum in (('probe_fixed', 64), ('probe_pool', 64)):
        addresses = sched[key]
        require(len(addresses) >= minimum and len({(a['image_id'], a['task_id']) for a in addresses}) == len(addresses)
                and all(images[a['image_id']]['split'] == 'probe' and a['task_id'] in {t['task_id'] for t in images[a['image_id']]['tasks']}
                        for a in addresses), 'probe addresses on probe photographs')
    require(len(sched['probe_fixed']) == 64, 'sixty-four fixed probes')
    for a in bank['anchors']:
        require(images[a['image_id']]['split'] == 'anchor' and a['prompt'] == ANCHOR_PROMPT, 'anchor photographs outside the teaching pool')
    return images


def prepare(root, index, path_mappings=None, check_images=True):
    """Authenticate the bank and selected image bytes; no labels, no model."""
    from PIL import Image, ImageOps
    root = Path(root); cfg = read(root / 'config.json'); roster = validate_config(cfg)
    require(type(index) is int and 0 <= index < len(roster), 'released worker index')
    require(cfg['bank_sha256'] == sha(root / 'bank.json'), 'pinned bank bytes')
    bank = read(root / 'bank.json'); images = validate_bank(bank)
    mappings = dict(path_mappings or {})
    def local(value):
        path = Path(value)
        matches = [(Path(a), Path(b)) for a, b in mappings.items() if path == Path(a) or Path(a) in path.parents]
        require(path.is_absolute() and len(matches) <= 1, 'absolute unambiguous dependency paths')
        return matches[0][1] / path.relative_to(matches[0][0]) if matches else path
    image_root = local(cfg['source_data_root'])
    worker = roster[index]
    used = {c['image_id'] for w in bank['schedules']['contexts'] for c in w}
    used |= {a['image_id'] for a in bank['schedules']['probe_fixed']} | {a['image_id'] for a in bank['schedules']['probe_pool']}
    if worker['anchor_weight'] > 0 and cfg.get('anchor_source', 'describe') == 'describe':
        used |= {a['image_id'] for a in bank['anchors']}
    tasks = {}
    for identity in sorted(used):
        row = images[identity]
        if check_images:
            path = image_root / row['image_path']
            require(path.is_file() and not path.is_symlink() and sha(path) == row['image_sha256'], 'frozen selected image bytes')
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
                try:
                    require(list(image.size) == row['image_size'] and hashlib.sha256(image.tobytes()).hexdigest() == row['image_rgb_sha256'],
                            'canonical selected pixels')
                finally:
                    image.close()
        for t in row['tasks']:
            tasks[identity, t['task_id']] = dict(t, image_id=identity)
    settings = dict(bank['settings'], windows=cfg['total_windows'], runtime_limit_seconds=cfg['runtime_limit_seconds'])
    receipt = dict(schema='natural-curriculum-preparation-v1', study=STUDY, worker=worker, learning_images=len(used),
                   tasks=len(tasks), families=sorted(bank['families']), references_loaded=False, image_bytes_verified=check_images)
    return dict(cfg=cfg, worker=worker, images={k: images[k] for k in used}, tasks=tasks, schedules=bank['schedules'],
                anchors=bank['anchors'], vocabulary=list(bank['vocabulary']), settings=settings, receipt=receipt, image_root=image_root)


# ----------------------------------------------------------------------------- model binding

def bind(model):
    """The pinned scoring/backward functions bound to this backbone's token ids."""
    tok = model.processor.tokenizer
    yes, no = (tok.encode(text, add_special_tokens=False) for text in ('YES', 'NO'))
    require(len(yes) == len(no) == 1 and yes[0] != no[0], 'single-token policy verbalizers')
    yes, no, end = yes[0], no[0], model.target_eos_id
    if (yes, no, end) == (13602, 8725, 248046):
        return dict(candidate_scores=nt.semantic_candidate_scores, set_score=nt.conjunction_set_score,
                    backward_answers=nt.backward_answers, verbalizers=[yes, no], chat_end=end)
    from .multibackbone_model import bind_literals
    return dict(candidate_scores=bind_literals(nt.semantic_candidate_scores, {13602: yes, 8725: no}, {13602: 1, 8725: 1}),
                set_score=bind_literals(nt.conjunction_set_score, {248046: end}, {248046: 2}),
                backward_answers=bind_literals(nt.backward_answers, {248046: end}, {248046: 1}),
                verbalizers=[yes, no], chat_end=end)


def make_model(cfg, seed):
    """Construct the pinned model class under its own rate contract, then apply this study's rates."""
    compliant = dict(cfg, initialization_seed=seed, solver_lr=2e-5, proposer_lr=2e-4)
    if cfg['model'].get('id') == 'qwen35_9b' or cfg['model'].get('class', 'Qwen3_5ForConditionalGeneration') == 'Qwen3_5ForConditionalGeneration':
        compliant['proposer_lr'] = 2e-5  # vt.Model's generic contract; the study rate is applied below
        model = vt.Model(compliant)
    else:
        from .multibackbone_model import MultiBackboneModel
        model = MultiBackboneModel(compliant)
    for role in ('solver', 'proposer'):
        for group in model.optimizers[role].param_groups:
            group['lr'] = cfg[role + '_lr']
    return model


def set_learning_rate(model, role, value):
    for group in model.optimizers[role].param_groups:
        group['lr'] = value


# ----------------------------------------------------------------------------- one window

def flatten_gradient(model, role):
    torch = model.torch
    parts = [p.grad.detach().reshape(-1).double().cpu() for _, p in model.named[role]]
    require(all(bool(torch.isfinite(x).all()) for x in parts), 'finite role gradient')
    return torch.cat(parts)


def draw_index(seed_parts, probabilities):
    threshold = random.Random(address_seed(*seed_parts)).random(); cumulative = 0.
    for j, p in enumerate(probabilities):
        cumulative += p
        if threshold < cumulative:
            return j, threshold
    return len(probabilities) - 1, threshold


def window_probes(prepared, w):
    worker, sched = prepared['worker'], prepared['schedules']
    if worker['probe_mode'] == 'fixed':
        return list(sched['probe_fixed'])
    pool = list(sched['probe_pool'])
    return random.Random(address_seed(worker['seed'], 'curriculum', 'probes', w)).sample(pool, 64)


def window_anchors(prepared, w, update):
    worker = prepared['worker']
    if worker['anchors_per_update'] == 0:
        return []
    return random.Random(address_seed(worker['seed'], 'curriculum', 'anchors', w, update)).sample(prepared['anchors'], worker['anchors_per_update'])


def reasoned_anchors(prepared, w, update, pool):
    """The update's reasoned anchors: kept base solutions, drawn by seed (pool = the run's reasoned_targets)."""
    worker = prepared['worker']; kept = sorted(k for k, e in pool.items() if e['kept'])
    require(len(kept) >= worker['anchors_per_update'], 'enough kept reasoned solutions')
    picked = random.Random(address_seed(worker['seed'], 'curriculum', 'reasoned', w, update)).sample(kept, worker['anchors_per_update'])
    return [dict(pool[k], key=k) for k in picked]


def reasoned_candidates(prepared):
    """Program-verified questions on teaching images for the reasoning pool: per question family, up to
    reasoned_per_family, at most one per image, images in seeded hash order (identical on every rank)."""
    from . import question_grammar as qg
    cfg, vocab = prepared['cfg'], prepared['vocabulary']; per = cfg['reasoned_per_family']
    train = sorted({c['image_id'] for w in prepared['schedules']['contexts'] for c in w},
                   key=lambda i: hashlib.sha256(f'{prepared["worker"]["seed"]}|reasoned|{i}'.encode()).hexdigest())
    chosen = {f: [] for f in REASONED_FAMILIES}
    for identity in train:
        if all(len(v) >= per for v in chosen.values()):
            break
        facts = prepared['images'][identity]['facts']; taken = set()
        lines = qg.candidate_lines(facts, vocab)
        random.Random(address_seed(prepared['worker']['seed'], 'reasoned', identity)).shuffle(lines)
        for line in lines:
            verdict, spec, task = qg.verify(line, facts, vocab)
            if verdict == 'valid' and task['family'] not in taken and len(chosen[task['family']]) < per:
                taken.add(task['family']); chosen[task['family']].append(dict(image_id=identity, task=task))
    return [c for f in REASONED_FAMILIES for c in chosen[f]]


def backward_sequence(model, image, prompt, ids, weight, guard):
    """One weighted negative log-likelihood backward of a fixed token sequence (anchor targets)."""
    guard(); lp = model.sequence_logps(image, prompt, ids, role='solver', grad=True)
    values = lp.detach().cpu().double().tolist(); loss = -(weight * lp.double().sum()); value = float(loss.detach())
    loss.backward(); del loss, lp; model.finish_backward()
    return dict(token_logprobs=values, summed_logp=math.fsum(values), weight=weight, loss=value)


def sample_answers(model, prepared, image, task, seed_parts, guard):
    """N temperature-one samples of the current Solver; canonical answers where they parse, else the raw text."""
    cfg = prepared['cfg']; prompt = vt.solver_prompt(task['question']); answers = []
    for k in range(cfg['agreement_samples']):
        guard(); raw = model.generation(image, prompt, max_new_tokens=cfg['max_solver_tokens'], seed=address_seed(*seed_parts, k))
        if 'answer_vocabulary' in task and task['answer_vocabulary'] is None:   # free-text families (OCR)
            text = ' '.join(raw['text'].split()).rstrip('.') if raw.get('terminated') else ''
            answers.append(text or 'unclear'); continue
        parsed = nt.canonical_answer(raw, task.get('answer_vocabulary') or prepared['vocabulary'])
        answers.append(parsed if parsed is not None else ' '.join(raw['text'].split()) or 'unclear')
    counts = {}
    for a in answers:
        counts[a] = counts.get(a, 0) + 1
    n = len(answers); entropy = -sum(c / n * math.log(c / n) for c in counts.values())
    majority = max(sorted(counts), key=lambda a: counts[a])
    reward = math.exp(-(entropy - cfg['entropy_center']) ** 2 / (2 * cfg['entropy_width'] ** 2))
    return dict(samples=answers, histogram=counts, entropy_nats=entropy, majority=majority, entropy_reward=reward)


class Dist:
    """Data-parallel helper: one process per GCD, objects over gloo, gradients summed (never averaged)."""
    def __init__(self, backend='nccl', timeout_seconds=1800):
        import torch
        import torch.distributed as dist
        self.torch, self.dist = torch, dist
        self.rank = int(os.environ['RANK']); self.world = int(os.environ['WORLD_SIZE'])
        require(self.world in (2, 4, 8, 16) and 0 <= self.rank < self.world and not dist.is_initialized(), 'fresh data-parallel group')
        timeout = datetime.timedelta(seconds=timeout_seconds)
        dist.init_process_group(backend=backend, init_method='env://', timeout=timeout)
        self.objects = dist.new_group(ranks=list(range(self.world)), backend='gloo', timeout=timeout)
        self.leader = self.rank == 0
    def gather(self, value):
        out = [None] * self.world
        self.dist.all_gather_object(out, value, group=self.objects)
        return out
    def broadcast(self, value, source=0):
        box = [value if self.rank == source else None]
        self.dist.broadcast_object_list(box, src=source, group=self.objects)
        return box[0]
    def barrier(self):
        self.dist.barrier(group=self.objects)
    def sum_gradients(self, model, role):
        for _, parameter in model.named[role]:
            if parameter.grad is None:
                parameter.grad = self.torch.zeros_like(parameter)
            self.dist.all_reduce(parameter.grad, op=self.dist.ReduceOp.SUM)
    def close(self):
        self.dist.destroy_process_group()


def mine(dist, i):
    return dist is None or i % dist.world == dist.rank


def shared(dist, fn):
    """Run rank-local work; if any rank fails, every rank raises the same error (no hung collectives)."""
    try:
        value, error = fn(), None
    except (RuntimeError, ValueError) as caught:
        value, error = None, f'{type(caught).__name__}: {caught}'
    if dist is not None:
        errors = [e for e in dist.gather(error) if e]
        if errors:
            raise RuntimeError('rank failure: ' + errors[0])
    elif error:
        raise RuntimeError(error)
    return value


def gathered(dist, rows, key=lambda r: r.get('item', 0)):
    if dist is None:
        return rows
    return sorted((r for part in dist.gather(rows) for r in part), key=key)


def with_rng(model, fn):
    """Run fn and put the shared RNG back, so ranks that sampled stay identical to ranks that did not."""
    import random as _random
    torch = model.torch
    saved = (_random.getstate(), torch.get_rng_state().clone(),
             [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None)
    try:
        return fn()
    finally:
        _random.setstate(saved[0]); torch.set_rng_state(saved[1])
        if saved[2] is not None:
            torch.cuda.set_rng_state_all(saved[2])


def collect_window(model, prepared, w, open_image, guard, live, state, bound, targets, anchor_targets, dist=None):
    cfg, worker, tasks, images = (prepared[k] for k in ('cfg', 'worker', 'tasks', 'images'))
    seed, proposer, credit, objective = worker['seed'], worker['proposer'], worker['credit'], worker['objective']
    tolerance = cfg['score_replay_tolerance']; calls_before = dict(model.calls)
    def role_hash(role):
        return state_hash(model.capture_role(role, include_rng=False))
    sampled = {}
    def task_for(identity, task_id):
        task = tasks[identity, task_id]
        if worker['targets'] == 'self_greedy':
            return dict(task, answers=[targets[identity + '|' + task_id]])
        if worker['targets'] == 'majority':
            return dict(task, answers=[sampled[identity, task_id]['majority']]) if (identity, task_id) in sampled else task
        return task
    incoming = model.capture_role('solver'); incoming_hash = state_hash(incoming); incoming_p = role_hash('proposer')
    initial_steps = dict(model.steps); probes = window_probes(prepared, w)
    contexts = prepared['schedules']['contexts'][w % len(prepared['schedules']['contexts'])]
    events = []
    def score_probes(stage, branch=None):
        def work():
            rows = []
            for item, address in enumerate(probes):
                if not mine(dist, item):
                    continue
                guard(); live(stage, window=w, branch=branch, item=item)
                identity, task_id = address['image_id'], address['task_id']
                with open_image(identity) as image:
                    prediction = bound['set_score'](model, image, tasks[identity, task_id], tolerance, guard)
                rows.append(dict(kind='probe_score', stage=stage, window=w, branch=branch, item=item, image_id=identity,
                                 task_id=task_id, image_rgb_sha256=images[identity]['image_rgb_sha256'], **prediction))
            return rows
        rows = gathered(dist, shared(dist, work))
        require([r['item'] for r in rows] == list(range(len(probes))), 'complete probe population')
        return rows
    before_rows = score_probes('probe_before'); before = [r['score'] for r in before_rows]; events.extend(before_rows)
    events.append(dict(kind='window_start', window=w, solver_state=incoming_hash, proposer_state=incoming_p,
                       contexts=contexts, probes=probes, probe_before=before, logical_steps=initial_steps, credit_state=dict(state)))
    # Menus: each rank scores its contexts; everyone gets every menu.
    def menu_work():
        rows = []
        for item, context in enumerate(contexts):
            if not mine(dist, item):
                continue
            guard(); identity = context['image_id']
            keyed = sorted(((nt.conjunction_question_json(tasks[identity, t]).encode('utf-8'), t) for t in context['task_ids']))
            require(len({k for k, _ in keyed}) == len(keyed), 'unique question-text action identities')
            ids = [t for _, t in keyed]; candidates = [tasks[identity, t] for t in ids]
            if proposer == 'uniform':
                prompts = completions = lps = None; scores = [0.] * len(ids); probabilities = [1. / len(ids)] * len(ids)
            else:
                with open_image(identity) as image:
                    prompts, completions, lps, scores = bound['candidate_scores'](model, image, candidates, guard, nt.conjunction_candidate_prompt)
                logz = nt.logsumexp(scores); probabilities = [math.exp(x - logz) for x in scores]
            rows.append(dict(item=item, identity=identity, ids=ids, families=[t['family'] for t in candidates], prompts=prompts,
                             completions=completions, lps=lps, scores=scores, probabilities=probabilities))
        return rows
    menus = gathered(dist, shared(dist, menu_work))
    require([m['item'] for m in menus] == list(range(len(contexts))), 'complete menu population')
    choice = {(item, branch): draw_index((seed, 'curriculum', 'proposal', w, item, branch), menus[item]['probabilities'])
              for item in range(len(menus)) for branch in range(2)}
    if worker['targets'] == 'majority' or credit == 'entropy':
        keys = sorted({(menus[i]['identity'], menus[i]['ids'][choice[i, b][0]]) for i in range(len(menus)) for b in range(2)})
        def sample_work():
            rows = []
            for k, (identity, task_id) in enumerate(keys):
                if not mine(dist, k):
                    continue
                with open_image(identity) as image:
                    rows.append(dict(item=k, key=[identity, task_id], **with_rng(model, lambda: sample_answers(
                        model, prepared, image, tasks[identity, task_id], (seed, 'curriculum', 'samples', w, identity, task_id), guard))))
            return rows
        for row in gathered(dist, shared(dist, sample_work)):
            sampled[tuple(row['key'])] = {k: v for k, v in row.items() if k not in ('item', 'key')}
            events.append(dict(kind='solver_samples', window=w, image_id=row['key'][0], task_id=row['key'][1], **sampled[tuple(row['key'])]))
    batches = [[], []]
    for item, menu in enumerate(menus):
        identity, ids = menu['identity'], menu['ids']
        for branch in range(2):
            selected, threshold = choice[item, branch]
            task = task_for(identity, ids[selected])
            answer_index = random.Random(address_seed(seed, 'curriculum', 'target', w, item, branch)).randrange(len(task['answers']))
            action = dict(image_id=identity, task_id=ids[selected], selected_index=selected, answer_index=answer_index,
                          token_ids=None if proposer == 'uniform' else menu['completions'][selected],
                          token_logprobs=None if proposer == 'uniform' else menu['lps'][selected],
                          prompt=None if proposer == 'uniform' else menu['prompts'][selected])
            batches[branch].append(action)
            events.append(dict(kind='proposal', window=w, branch=branch, item=item, image_id=identity, menu_task_ids=ids,
                               menu_families=menu['families'], menu_summed_scores=menu['scores'], probabilities=menu['probabilities'],
                               draw_uniform=threshold, selected_task_id=ids[selected], selected_index=selected,
                               selected_log_probability=math.log(menu['probabilities'][selected]), selected_answer_index=answer_index,
                               menu_answer_counts=[len(task_for(identity, t)['answers']) for t in ids], proposer=proposer,
                               image_rgb_sha256=images[identity]['image_rgb_sha256']))
    require(role_hash('proposer') == incoming_p and role_hash('solver') == state_hash({k: v for k, v in incoming.items() if k != 'rng'}),
            'scores preserve both roles')
    def accumulate(actions, weight_scale=.25, branch=None, update=None, probe=False):
        """Rank-local backward of this rank's share of a batch; returns rows (gradients are NOT reduced here)."""
        rows = []
        for item, action in enumerate(actions):
            if not mine(dist, item):
                continue
            guard(); live('probe_gradient' if probe else 'solver_backward', window=w, branch=branch, update=update, item=item)
            task = tasks[action['image_id'], action['task_id']] if probe else task_for(action['image_id'], action['task_id'])
            with open_image(action['image_id']) as image:
                info = bound['backward_answers'](model, image, task, 'set' if probe else objective,
                                                 0 if probe else action['answer_index'], weight_scale, tolerance, guard)
            if not probe:
                rows.append(dict(kind='solver_example', window=w, branch=branch, update=update, item=item, image_id=action['image_id'],
                                 task_id=action['task_id'], family=task['family'], targets=worker['targets'], **info))
        return rows
    def teach(branch, update, actions):
        """One Solver update on a batch (plus the window's anchors); returns its event rows."""
        model.activate('solver'); model.model.zero_grad(set_to_none=True)
        anchors = window_anchors(prepared, w, update)
        def work():
            rows = accumulate(actions, branch=branch, update=update)
            for item, anchor in enumerate(anchors):
                if not mine(dist, len(actions) + item):
                    continue
                live('anchor_backward', window=w, branch=branch, update=update, item=item)
                with open_image(anchor['image_id']) as image:
                    info = backward_sequence(model, image, vt.solver_prompt(anchor['prompt']), anchor_targets[anchor['image_id']],
                                             worker['anchor_weight'] / len(anchors), guard)
                rows.append(dict(kind='anchor_example', window=w, branch=branch, update=update, item=item, image_id=anchor['image_id'], **info))
            return rows
        rows = gathered(dist, shared(dist, work), key=lambda r: (r['kind'], r['item']))
        if dist is not None:
            dist.sum_gradients(model, 'solver')
        norm = model.step('solver')
        rows.append(dict(kind='solver_step', window=w, branch=branch, update=update, gradient_norm=norm, step=dict(model.last_step)))
        return rows
    if credit == 'alignment':
        probe_actions = [dict(image_id=a['image_id'], task_id=a['task_id']) for a in probes]
        model.activate('solver'); model.model.zero_grad(set_to_none=True)
        shared(dist, lambda: accumulate(probe_actions, weight_scale=1. / len(probes), probe=True))
        if dist is not None:
            dist.sum_gradients(model, 'solver')
        g_probe = flatten_gradient(model, 'solver'); model.model.zero_grad(set_to_none=True)
        alignment = []
        for branch in range(2):
            shared(dist, lambda: accumulate(batches[branch], branch=branch))
            if dist is not None:
                dist.sum_gradients(model, 'solver')
            g = flatten_gradient(model, 'solver'); model.model.zero_grad(set_to_none=True)
            denominator = float(g.norm()) * float(g_probe.norm())
            alignment.append(float(g.dot(g_probe)) / denominator if denominator > 0 else 0.)
        require(model.steps == initial_steps and role_hash('solver') == state_hash({k: v for k, v in incoming.items() if k != 'rng'}),
                'gradient measurement leaves the Solver unchanged')
        model.restore_role(incoming)
        for branch in range(2):
            events.extend(teach(branch, 0, batches[branch]))  # both batches are committed, one update each
        results = [dict(utility=a, alignment=True) for a in alignment]
        delta = alignment[0] - alignment[1]; commit = None; committed_solver = role_hash('solver')
        events.append(dict(kind='branch_alignment', window=w, alignment=alignment, delta=delta, incoming_state=incoming_hash,
                           committed_state=committed_solver, probe_gradient_norm=float(g_probe.norm())))
    else:
        endpoints, results = [], []
        for branch in range(2):
            model.restore_role(incoming)
            for update in range(2):
                events.extend(teach(branch, update, batches[branch]))
            require(role_hash('proposer') == incoming_p, 'solver updates preserve proposer')
            after_rows = score_probes('probe_after', branch); events.extend(after_rows)
            results.append(nt.conjunction_log_progress(before, [r['score'] for r in after_rows]))
            endpoints.append(model.capture_role('solver'))
            events.append(dict(kind='branch', window=w, branch=branch, probe_before=before, probe_after=[r['score'] for r in after_rows],
                               incoming_state=incoming_hash, endpoint_state=state_hash(endpoints[-1]), **results[-1],
                               logical_steps=dict(initial_steps, solver=initial_steps['solver'] + 2)))
        delta = results[0]['utility'] - results[1]['utility']
        commit_seed = address_seed(seed, 'curriculum', 'independent_commit', w); commit = commit_seed % 2
        model.restore_role(endpoints[commit]); committed_solver = role_hash('solver')
    # Proposer credit: the released +-Delta/2 convention, scaled by the declared credit.
    if credit == 'paired_normalized':
        scale = max(math.sqrt(state['rms2']), cfg['credit_floor']); signal = delta / scale
    elif credit == 'paired_sign':
        scale = None; signal = (delta > 0) - (delta < 0)
    elif credit == 'entropy':
        scale = None; signal = None
    else:
        scale = None; signal = delta
    if credit in ('paired', 'paired_normalized'):
        state['rms2'] = cfg['credit_decay'] * state['rms2'] + (1 - cfg['credit_decay']) * delta * delta
    state['windows'] += 1
    p_norm = p_step = None
    def proposer_terms():
        """(branch, item, prompt, completion, recorded, coefficient, extra) for every Proposer log-prob term."""
        terms = []
        if credit == 'entropy':
            rewards = [sampled[a['image_id'], a['task_id']]['entropy_reward'] for b in batches for a in b]
            baseline = sum(rewards) / len(rewards)
            for branch, actions in enumerate(batches):
                for item, action in enumerate(actions):
                    menu = menus[item]; advantage = rewards[4 * branch + item] - baseline
                    for j in range(len(menu['ids'])):
                        weight = advantage * ((j == action['selected_index']) - menu['probabilities'][j])
                        for k, sign, name in ((0, 1., 'YES'), (1, -1., 'NO')):
                            terms.append((branch, item, menu['prompts'][j], menu['completions'][j][k], menu['lps'][j][k], -weight * sign,
                                          dict(candidate=j, verbalizer=name, task_id=menu['ids'][j], entropy_reward=rewards[4 * branch + item],
                                               baseline=baseline, hypothetical=False)))
        else:
            for branch, actions in enumerate(batches):
                paired = (-.5 if branch == 0 else .5) * signal; coefficient = paired if proposer == 'learned' else 0.
                for item, action in enumerate(actions):
                    for j, sign, name in ((0, 1., 'YES'), (1, -1., 'NO')):
                        terms.append((branch, item, action['prompt'], action['token_ids'][j], action['token_logprobs'][j], coefficient * sign,
                                      dict(verbalizer=name, task_id=action['task_id'], hypothetical=proposer == 'frozen')))
        return terms
    if proposer != 'uniform':
        terms = proposer_terms()
        model.activate('proposer'); model.model.zero_grad(set_to_none=True)
        def work():
            rows = []
            for n, (branch, item, prompt, completion, recorded, coefficient, extra) in enumerate(terms):
                if not mine(dist, n):
                    continue
                guard(); live('proposer_backward', window=w, branch=branch, item=item, term=n)
                image_id = batches[branch][item]['image_id']
                with open_image(image_id) as image:
                    lp = model.sequence_logps(image, prompt, completion, role='proposer', grad=True)
                    values = lp.detach().cpu().double().tolist()
                    residual = max(abs(a - b) for a, b in zip(values, recorded))
                    require(len(values) == len(recorded) and residual <= tolerance, 'unchanged proposer score replay')
                    loss = coefficient * lp.double().sum(); loss_value = float(loss.detach())
                    loss.backward(); del loss, lp; model.finish_backward()
                rows.append(dict(kind='proposer_score', window=w, branch=branch, item=item, term=n, image_id=image_id, coefficient=coefficient,
                                 token_ids=completion, token_logprobs=values, loss=loss_value, maximum_replay_residual=residual, **extra))
            return rows
        events.extend(gathered(dist, shared(dist, work), key=lambda r: r['term']))
        if proposer == 'learned':
            if dist is not None:
                dist.sum_gradients(model, 'proposer')
            p_norm = model.step('proposer'); p_step = dict(model.last_step)
        else:
            model.model.zero_grad(set_to_none=True)
            require(role_hash('proposer') == incoming_p, 'full frozen proposer identity')
    require(role_hash('solver') == committed_solver and state_hash(incoming) == incoming_hash, 'immutable solver transaction')
    require(model.steps['proposer'] == initial_steps['proposer'] + (proposer == 'learned')
            and model.steps['solver'] == initial_steps['solver'] + 2, 'two committed Solver updates and at most one Proposer update')
    calls = {k: model.calls[k] - calls_before[k] for k in model.calls}
    full_states = {r: state_hash(model.capture_role(r)) for r in model.named}
    if dist is not None:
        copies = dist.gather(full_states)
        require(all(c == copies[0] for c in copies), 'every rank holds the identical committed roles and RNG')
        per_rank = dist.gather(calls); calls = {k: sum(c[k] for c in per_rank) for k in calls}
    events.append(dict(kind='window_complete', window=w, seconds=None, utilities=[r['utility'] for r in results], delta=delta,
                       credit=credit, credit_signal=signal, credit_scale=scale, credit_state=dict(state), commit_branch=commit,
                       proposer_gradient_norm=p_norm, proposer_step=p_step, solver_state=committed_solver,
                       proposer_state=role_hash('proposer'), logical_steps=dict(model.steps), calls=calls,
                       world_size=1 if dist is None else dist.world, full_states=full_states))
    return events


# ----------------------------------------------------------------------------- base-model targets

def base_targets(model, prepared, open_image, guard, kind, dist=None):
    """Greedy base-Solver outputs, generated once before any update and then frozen (sharded across ranks)."""
    if dist is not None:
        part = shared(dist, lambda: _base_targets(model, prepared, open_image, guard, kind, dist))
        merged = {}
        for piece in dist.gather(part):
            merged.update(piece)
        return dict(sorted(merged.items()))
    return _base_targets(model, prepared, open_image, guard, kind, None)


def _base_targets(model, prepared, open_image, guard, kind, dist):
    require(model.steps == dict(solver=0, proposer=0), 'targets come from the untrained base Solver')
    out = {}
    if kind == 'self':
        keys = sorted({(c['image_id'], t) for w in prepared['schedules']['contexts'] for c in w for t in c['task_ids']})
        for n, (identity, task_id) in enumerate(keys):
            if not mine(dist, n):
                continue
            guard(); task = prepared['tasks'][identity, task_id]
            with open_image(identity) as image:
                raw = model.generation(image, vt.solver_prompt(task['question']), max_new_tokens=prepared['cfg']['max_solver_tokens'])
            text = ' '.join(raw['text'].split())
            out[identity + '|' + task_id] = text if text else 'unclear'
    elif kind == 'reasoned':
        from . import question_grammar as qg
        for n, c in enumerate(reasoned_candidates(prepared)):
            if not mine(dist, n):
                continue
            guard(); task = c['task']; prompt = qg.reasoned_question(task)
            with open_image(c['image_id']) as image:
                raw = model.generation(image, prompt, max_new_tokens=REASONED_TOKENS)
            final = qg.final_answer(raw['text']); ids = [t for t in raw['token_ids'] if t not in model.eos]
            out['%04d|%s|%s' % (n, c['image_id'], task['task_id'])] = dict(
                image_id=c['image_id'], family=task['family'], question=task['question'], answers=task['answers'], prompt=prompt,
                text=raw['text'], final=final, terminated=bool(raw['terminated']), ids=ids + [model.target_eos_id],
                kept=bool(raw['terminated']) and bool(ids) and qg.answer_matches(task, final))
    else:
        for n, anchor in enumerate(prepared['anchors']):
            if not mine(dist, n):
                continue
            guard()
            with open_image(anchor['image_id']) as image:
                raw = model.generation(image, vt.solver_prompt(anchor['prompt']), max_new_tokens=ANCHOR_TOKENS[anchor['prompt']])
            ids = [t for t in raw['token_ids'] if t not in model.eos]
            require(ids, 'nonempty anchor description')
            out[anchor['image_id']] = ids + [model.target_eos_id]
    return out


# ----------------------------------------------------------------------------- run

def validate_checkpoint(payload, cfg, index, config_sha, freeze_sha):
    worker = workers(cfg)[index]; n = payload['next_window']
    require(payload['schema'] == SCHEMA and payload['checkpoint_schema'] == CHECKPOINT_SCHEMA and payload['study'] == STUDY
            and payload['worker_index'] == index and payload['worker'] == worker and payload['config_sha256'] == config_sha
            and payload['freeze_sha256'] == freeze_sha and payload['bank_sha256'] == cfg['bank_sha256']
            and type(n) is int and 0 < n <= cfg['total_windows'], 'same-study checkpoint boundary')
    steps = dict(solver=2 * n, proposer=n if worker['proposer'] in ('learned', 'generative_learned') else 0)
    if worker['proposer'].startswith('generative'):  # an update with no valid question is skipped and recorded
        require(0 < payload['logical_steps']['solver'] <= 2 * n, 'bounded Solver updates')
        steps['solver'] = payload['logical_steps']['solver']
    require(payload['logical_steps'] == steps and set(payload['roles']) == {'solver', 'proposer'}, 'complete logical role population')
    for role, s in payload['roles'].items():
        require(s['role'] == role and s['step'] == steps[role] and state_hash(s) == payload['full_states'][role], 'complete role digest')
    require(set(payload['credit_state']) == {'rms2', 'windows'} and payload['credit_state']['windows'] == n, 'carried credit state')
    cursor = 0
    for segment in payload['records_chain']:
        require(segment['start_window'] == cursor and cursor < segment['stop_window'] <= n, 'contiguous committed record chain')
        cursor = segment['stop_window']
    require(cursor == n, 'all accepted windows accounted')
    return steps


def run(project, root, index, stop_window=None, resume_checkpoint=None, resume_sha256=None):
    from PIL import Image, ImageOps
    project, root = Path(project), Path(root); began = time.monotonic()
    frozen = vt.authenticate(project, root); prepared = prepare(root, index); cfg = prepared['cfg']; worker = prepared['worker']
    release = read(root / 'release.json')
    require(release['schema'] == SCHEMA.replace('-v1', '-release-v1') and release['status'] == 'RELEASED' and release['gpu_authorized'] is True
            and release['study'] == STUDY and release['config_sha256'] == sha(root / 'config.json')
            and release['freeze_sha256'] == sha(root / 'freeze.json'), 'explicit release of this exact finite run')
    require({'src/curriculum_train.py', 'src/natural_train.py', 'src/verified_train.py', 'src/natural_evidence.py'} <= set(frozen['source']),
            'shared implementation sources held')
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job and job.isdigit() and int(job) > 0, 'allocated job ownership')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    require(world == cfg['distributed_world_size'], 'process count equals the released world size')
    deadline = datetime.datetime.fromisoformat(release['deadline_utc'].replace('Z', '+00:00'))
    require(deadline.tzinfo is not None and datetime.datetime.now(datetime.timezone.utc) < deadline, 'finite release deadline')
    output = root / 'outputs' / str(index); segment = output / 'segments' / job; start = 0; prior = None
    require((resume_checkpoint is None) == (resume_sha256 is None), 'complete resume path/hash pair')
    if resume_checkpoint is not None:
        checkpoint = Path(resume_checkpoint); require(checkpoint.is_absolute() and sha(checkpoint) == resume_sha256, 'literal predecessor payload')
        prior = read(checkpoint.with_suffix('.json')); start = prior['next_window']
        require(read(output / 'progress.json') == prior and prior['checkpoint_sha256'] == resume_sha256, 'resume only the latest published boundary')
    stop = cfg['total_windows'] if stop_window is None else stop_window
    require(start < stop <= cfg['total_windows'] and stop in cfg['checkpoint_windows'], 'fixed segment endpoint on a milestone')
    limit = min(cfg['runtime_limit_seconds'], int(os.environ.get('NS_RUNTIME_LIMIT', cfg['runtime_limit_seconds'])))
    binding = dict(schema=SCHEMA, study=STUDY, worker=index, arm=worker['arm'], seed=worker['seed'], model=cfg['model'], job_id=job,
                   config_sha256=sha(root / 'config.json'), freeze_sha256=sha(root / 'freeze.json'), bank_sha256=cfg['bank_sha256'],
                   release_sha256=sha(root / 'release.json'), segment_start_window=start, segment_stop_window=stop,
                   resume_checkpoint=None if prior is None else str(resume_checkpoint), resume_sha256=resume_sha256)
    def guard():
        require(time.monotonic() - began < limit and datetime.datetime.now(datetime.timezone.utc) < deadline, 'finite allocation/calendar guard')
    stream = lock = model = dist = None; leader = True
    def emit(kind, **fields):
        if not leader:
            return
        stream.write(json.dumps(dict(binding, kind=kind, elapsed_seconds=time.monotonic() - began, **fields), sort_keys=True, allow_nan=False) + '\n')
    def live(phase, **fields):
        if leader and segment.exists():
            p = segment / 'live.json'; q = p.with_suffix('.tmp')
            q.write_text(json.dumps(dict(binding, phase=phase, elapsed_seconds=time.monotonic() - began, **fields), sort_keys=True)); q.replace(p)
    def open_image(identity):
        with Image.open(prepared['image_root'] / prepared['images'][identity]['image_path']) as image:
            return ImageOps.exif_transpose(image).convert('RGB')
    try:
        if world > 1:
            dist = Dist(); leader = dist.leader
        if leader:
            output.mkdir(parents=True, exist_ok=True); lock = (output / 'worker.lock').open('a'); fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            segment.mkdir(parents=True, exist_ok=False)
        if dist is not None:
            dist.barrier()
        model = make_model(cfg, worker['seed']); bound = bind(model)
        base = {r: model.capture_role(r) for r in model.named}; base_roles = {r: state_hash({k: v for k, v in s.items() if k != 'rng'}) for r, s in base.items()}
        chain = []; state = dict(rms2=0., windows=0); rollbacks = 0; solver_lr = cfg['solver_lr']
        targets = anchor_targets = None
        if prior is not None:
            payload = model.torch.load(resume_checkpoint, map_location='cpu', weights_only=False)
            validate_checkpoint(payload, cfg, index, binding['config_sha256'], binding['freeze_sha256'])
            require(payload['base_role_states'] == base_roles, 'same seeded base initialization across segments')
            chain = payload['records_chain']; state = dict(payload['credit_state']); rollbacks = payload['rollbacks']; solver_lr = payload['solver_lr']
            for role in ('solver', 'proposer'):
                model.restore_role(payload['roles'][role])
            set_learning_rate(model, 'solver', solver_lr)
        if leader:
            stream = (segment / 'records.jsonl').open('x', buffering=1)
        reasoned = cfg.get('anchor_source', 'describe') == 'reasoned'
        for name, kind, needed in (('self_targets', 'self', worker['targets'] == 'self_greedy'),
                                   ('anchor_targets', 'anchor', worker['anchor_weight'] > 0 and not reasoned),
                                   ('reasoned_targets', 'reasoned', worker['anchor_weight'] > 0 and reasoned)):
            path = output / (name + '.json')
            if not needed:
                continue
            if prior is None and not path.exists():
                value = base_targets(model, prepared, open_image, guard, kind, dist)
                if leader:
                    vt.save_json(path, value)
            # A first segment that failed after writing these (before any checkpoint) left them behind: they are the
            # untrained base model's greedy outputs, identical on every attempt, so they are reused, not regenerated.
            if dist is not None:
                dist.barrier()
            value = read(path); digest = sha(path)
            require(prior is None or prior[name + '_sha256'] == digest, 'frozen base targets across segments')
            binding[name + '_sha256'] = digest
            if kind == 'self': targets = value
            else: anchor_targets = value
            if kind == 'reasoned':
                summary = {f: [sum(e['family'] == f for e in value.values()), sum(e['family'] == f and e['kept'] for e in value.values())]
                           for f in REASONED_FAMILIES}
                emit('reasoned_pool', candidates_kept=summary, kept=sum(e['kept'] for e in value.values()), candidates=len(value))
        entry = dict(binding, settings=prepared['settings'], base_role_states=base_roles, learning_rates=dict(solver=solver_lr, proposer=cfg['proposer_lr']),
                     verbalizers=bound['verbalizers'], chat_end=bound['chat_end'], bank_receipt=prepared['receipt'],
                     initial_full_states={r: state_hash(model.capture_role(r)) for r in model.named})
        emit('entry', **{k: v for k, v in entry.items() if k not in binding})
        if leader:
            vt.save_json(segment / 'entry.json', entry)
        model.calls = {k: 0 for k in model.calls}; final = None
        def checkpoint(n):
            if not leader:
                return dist.broadcast(None)
            roles = {r: model.capture_role(r) for r in model.named}; full = {r: state_hash(s) for r, s in roles.items()}
            stream.flush(); os.fsync(stream.fileno()); records = segment / 'records.jsonl'; size = records.stat().st_size
            history = chain + [dict(path=str(records), bytes=size, sha256=nt.scale_file_prefix(records, size), job_id=job, start_window=start, stop_window=n)]
            fields = dict(binding, checkpoint_schema=CHECKPOINT_SCHEMA, next_window=n, logical_steps=dict(model.steps), calls=dict(model.calls),
                          full_states=full, base_role_states=base_roles, records_chain=history, credit_state=dict(state), rollbacks=rollbacks,
                          solver_lr=solver_lr, checkpoint_boundary='after_commit_and_proposer_step')
            payload = dict(fields, worker=worker, worker_index=index, roles=roles)
            validate_checkpoint(payload, cfg, index, binding['config_sha256'], binding['freeze_sha256'])
            directory = output / 'checkpoints'; directory.mkdir(exist_ok=True); target = directory / ('window_%06d.pt' % n)
            require(not target.exists(), 'immutable full-state checkpoint')
            model.torch.save(payload, target.with_suffix('.tmp')); target.with_suffix('.tmp').replace(target)
            document = dict(fields, checkpoint_path=str(target), checkpoint_sha256=sha(target)); vt.save_json(target.with_suffix('.json'), document)
            tmp = output / 'progress.tmp'; vt.save_json(tmp, document); tmp.replace(output / 'progress.json')
            return dist.broadcast(document) if dist is not None else document
        last = None; slowest = 0.
        w = start
        while w < stop:
            # Stop cleanly at a window boundary when the allocation cannot fit two more windows; every rank agrees.
            go = time.monotonic() - began + 2 * slowest + 120 < limit
            if dist is not None:
                go = all(dist.gather(go))
            if not go:
                break
            guard(); tick = time.monotonic()
            snapshot = {r: model.capture_role(r) for r in model.named}; saved_state = dict(state)
            try:
                if cfg.get('budget_distill'):
                    from .budget_window import collect_budget_window
                    events = collect_budget_window(model, prepared, w, open_image, guard, live, state, bound, anchor_targets, dist)
                elif worker['proposer'].startswith('generative'):
                    from .generative_window import collect_generative_window
                    events = collect_generative_window(model, prepared, w, open_image, guard, live, state, bound, anchor_targets, dist)
                else:
                    events = collect_window(model, prepared, w, open_image, guard, live, state, bound, targets, anchor_targets, dist)
            except (ValueError, RuntimeError) as error:
                if cfg['on_nonfinite'] != 'rollback_halve_lr' or 'finite' not in str(error) or rollbacks >= cfg['max_rollbacks']:
                    raise
                rollbacks += 1; solver_lr /= 2; state = saved_state
                for role in ('solver', 'proposer'):
                    model.restore_role(snapshot[role])
                set_learning_rate(model, 'solver', solver_lr)
                emit('nonfinite_rollback', window=w, error=str(error), rollbacks=rollbacks, solver_lr=solver_lr)
                continue
            for row in events:
                row = dict(row); kind = row.pop('kind')
                if kind == 'window_complete':
                    row['seconds'] = time.monotonic() - tick
                emit(kind, **row)
            slowest = max(slowest, time.monotonic() - tick)
            w += 1
            if w % cfg['checkpoint_every_windows'] == 0 or w in cfg['checkpoint_windows'] or w == stop:
                final = last = checkpoint(w)
        if final is None or final['next_window'] != w:
            require(w > start, 'at least one window per allocation')
            final = last = checkpoint(w)
        emit('finished', logical_steps=dict(model.steps), calls=dict(model.calls), final_full_states=final['full_states'], rollbacks=rollbacks)
        if leader:
            stream.flush(); os.fsync(stream.fileno())
            vt.save_json(segment / 'complete.json', dict(final, status='SEGMENT_COMPLETE', study_complete=w == cfg['total_windows'],
                                                         records_sha256=sha(segment / 'records.jsonl'), references_loaded=False,
                                                         seconds=time.monotonic() - began, world_size=world))
        live('complete', next_window=w)
        if dist is not None:
            dist.barrier()
    except BaseException as error:
        if leader and segment.exists():
            vt.save_json(segment / 'failure.json', dict(binding, status='FAILED', error=type(error).__name__ + ': ' + str(error),
                                                        traceback=traceback.format_exc()))
        raise
    finally:
        if stream is not None: stream.close()
        if lock is not None: lock.close()
        if dist is not None: dist.close()


# ----------------------------------------------------------------------------- CPU self-check

class FakeModel:
    """A two-role toy with the Model surface the collector uses; logps depend on the role adapters."""
    def __init__(self, seed=0, chat_end=248046, verbalizers=(13602, 8725)):
        import torch
        self.torch = torch; torch.manual_seed(seed); random.seed(seed)
        self.target_eos_id = chat_end; self.eos = [chat_end]; self.verbalizers = verbalizers
        self.named = {r: [(r + '.w' + str(i), torch.nn.Parameter(torch.randn(3, dtype=torch.float64) * .1)) for i in range(2)]
                      for r in ('solver', 'proposer')}
        self.base = [p.detach().clone() for _, p in self.named['solver']]  # the toy 'adapters disabled' model
        self.optimizers = {r: torch.optim.SGD([p for _, p in v], lr=.05) for r, v in self.named.items()}
        self.steps = dict(solver=0, proposer=0); self.calls = dict(generation=0, sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0)
        self.graph_live = False; self.role = 'solver'; self.last_step = None
        self.model = self; self.processor = self
        class Tok:
            def encode(_, text, add_special_tokens=False):
                return [{'YES': verbalizers[0], 'NO': verbalizers[1]}.get(text)] if text in ('YES', 'NO') else [ord(c) for c in text]
        self.tokenizer = Tok()
    def zero_grad(self, set_to_none=True):
        for v in self.named.values():
            for _, p in v: p.grad = None
    def activate(self, role):
        require(not self.graph_live, 'no live graph'); self.role = role
    def target_ids(self, answer):
        require(type(answer) is str and answer.strip(), 'nonempty target')
        return [ord(c) for c in answer] + [self.target_eos_id]
    def _features(self, prompt, ids):
        h = hashlib.sha256((prompt + json.dumps(ids)).encode()).digest()
        return self.torch.tensor([[(h[(3 * i + j) % 32] / 255. - .5) for j in range(3)] for i in range(len(ids))], dtype=self.torch.float64)
    def sequence_logps(self, image, prompt, ids, role='solver', grad=False):
        self.activate(role); w = self.named[role][0][1] * self.named[role][1][1].sum()
        with self.torch.set_grad_enabled(grad):
            values = -self.torch.nn.functional.softplus(self._features(prompt, ids) @ w) - .3
        self.calls['sequence'] += 1; self.graph_live = bool(grad)
        return values
    def reference_logps(self, image, prompt, ids):
        require(not self.graph_live, 'no live graph')
        with self.torch.no_grad():
            return -self.torch.nn.functional.softplus(self._features(prompt, ids) @ (self.base[0] * self.base[1].sum())) - .3
    def finish_backward(self):
        require(self.graph_live, 'one live backward'); self.calls['backward'] += 1; self.graph_live = False
    LINES = ('exists | cat', 'exists | person', 'count | dog', 'relation | cat | left of | dog', 'closer | cat | dog',
             'exists | horse', 'what is this?', 'chart max | Sales', 'closer | cat | person')
    MULTI_LINES = ('chart diff | Sales | 2019 | 2018', 'chart range | Sales', 'chart diff | Sales | 2019 | 2016', 'chart max | Sales')
    HARD_LINES = ('chart mean | Sales', 'chart second | Sales', 'chart above | Sales | 2019', 'chart above | Sales | 2018',
                  'chart gap | 18-29 | Men | Women', 'chart gap | 50+ | Women | Men')
    PRACTICE = ('yes', 'no', '1', '2', 'cat', 'dog', 'A', 'B. dog', 'Looking at the image\nAnswer: 2', 'unclear')
    ASK_LINES = ('ask | How many cups are on the table?', 'ask | What color is the car on the left?', 'ask | Is there a cat?',
                 'ask | What | is this?', 'ask | Which animal is closest to the camera?', 'ask | What colour is it')
    OPEN = ('Answer: red', 'Looking closely.\nAnswer: Red.', 'Answer: the red', 'Answer: red', 'Answer: blue', 'Answer: 2', 'I am not sure', 'Answer: two')
    def generation(self, image, prompt, max_new_tokens, seed=None, role='solver'):
        if role == 'proposer':  # grammar lines, some valid, some unsupported or malformed; logps replayable
            lines = self.LINES + (self.MULTI_LINES if 'chart range |' in prompt else ()) + (self.HARD_LINES if 'chart mean |' in prompt else ())
            lines += self.ASK_LINES if '\nask | ' in prompt else ()
            h = int(hashlib.sha256((str(image) + str(seed) + str(self.named['proposer'][0][1].sum().item())).encode()).hexdigest(), 16)
            asked = re.search(r'write the question in the "([^"]+)" format', prompt) if 'chart range |' in prompt else None
            if asked and (h % 4 if 'chart mean |' in prompt else h % 2):  # multi-step runs: follow the assigned type half of the time (harder types: 3/4)
                lines = tuple(l for l in lines if l.startswith(asked.group(1) + ' |')) or lines
            text = lines[h % len(lines)]
            ids = [ord(c) for c in text] + [self.target_eos_id]
            lps = self.sequence_logps(image, prompt, ids, role='proposer').tolist(); self.activate('solver')
            self.calls['generation'] += 1
            return dict(text=text, token_ids=ids, token_logprobs=lps, terminated=True)
        self.calls['generation'] += 1; text = 'answer ' + hashlib.sha256(prompt.encode()).hexdigest()[:4]
        if 'Think step by step' in prompt:  # a worked solution whose final answer is sometimes the supported one
            text = 'Looking at the image.\nAnswer: ' + ['yes', 'no', '1', 'dog', 'cat'][int(hashlib.sha256((str(image) + prompt).encode()).hexdigest(), 16) % 5]
        if seed is not None and 'Think briefly' in prompt:  # open questions: answers that often agree; some cut off
            h = int(hashlib.sha256((prompt + str(seed) + str(image)).encode()).hexdigest(), 16)
            text = self.OPEN[h % len(self.OPEN)] if int(hashlib.sha256((prompt + str(image)).encode()).hexdigest(), 16) % 3 else self.OPEN[5]
            cut = h % 9 == 0; ids = [ord(c) for c in text] + ([] if cut else [self.target_eos_id])
            lps = self.sequence_logps(image, prompt, ids, role='solver').tolist()
            return dict(text=text, token_ids=ids, token_logprobs=lps, terminated=not cut)
        if seed is not None and ('single word or phrase' in prompt or 'from the given choices directly' in prompt):
            # practice: sometimes right, sometimes cut off; logps replayable under the current Solver
            h = int(hashlib.sha256((prompt + str(seed) + str(image)).encode()).hexdigest(), 16)
            text = self.PRACTICE[h % len(self.PRACTICE)]; cut = h % 7 == 0
            ids = [ord(c) for c in text] + ([] if cut else [self.target_eos_id])
            lps = self.sequence_logps(image, prompt, ids, role='solver').tolist()
            return dict(text=text, token_ids=ids, token_logprobs=lps, terminated=not cut)
        if seed is not None:
            text = ['cat', 'dog', 'person', 'unclear'][int(hashlib.sha256((prompt + str(seed)).encode()).hexdigest(), 16) % 4]
        return dict(text=text, token_ids=[ord(c) for c in text] + [self.target_eos_id], terminated=True)
    def capture_role(self, role, include_rng=True):
        value = dict(role=role, parameters={n: p.detach().clone() for n, p in self.named[role]}, step=self.steps[role],
                     optimizer=vt.clone_tree(self.optimizers[role].state_dict()))
        if include_rng: value['rng'] = dict(python=random.getstate(), torch=self.torch.get_rng_state().clone())
        return value
    def restore_role(self, value):
        role = value['role']
        with self.torch.no_grad():
            for n, p in self.named[role]: p.copy_(value['parameters'][n])
        self.optimizers[role].load_state_dict(vt.clone_tree(value['optimizer'])); self.steps[role] = value['step']
        if 'rng' in value: random.setstate(value['rng']['python']); self.torch.set_rng_state(value['rng']['torch'])
        self.zero_grad(); self.activate(role)
    def step(self, role):
        params = [p for _, p in self.named[role]]
        require(all(p.grad is not None and bool(self.torch.isfinite(p.grad).all()) for p in params), 'finite role gradients')
        before = state_hash(dict(self.named[role])); norm = float(self.torch.nn.utils.clip_grad_norm_(params, 1.))
        self.optimizers[role].step(); self.steps[role] += 1; self.calls[role + '_optimizer'] += 1; self.zero_grad()
        self.last_step = dict(role=role, logical_step=self.steps[role], parameters_changed=before != state_hash(dict(self.named[role])))
        return norm


def fake_prepared(arm, seed=7, families=('conjunction', 'count')):
    vocab = ['cat', 'dog', 'person']; images, tasks = {}, {}
    def image(identity, split):
        images[identity] = dict(image_id=identity, split=split, image_rgb_sha256='rgb' + identity, image_path=identity + '.png')
    contexts = []
    for w in range(2):
        window = []
        for i in range(4):
            identity = f'train{w}{i}'; image(identity, 'train'); menu = []
            for j in range(3):
                family = families[j % len(families)]
                t = dict(task_id=f'{family}:{identity}:{j}', family=family, question=f'question {identity} {j}',
                         answers=['cat', 'dog'] if j == 0 else [str(j)] if family == 'count' else ['person'])
                tasks[identity, t['task_id']] = dict(t, image_id=identity); menu.append(t['task_id'])
            window.append(dict(image_id=identity, task_ids=menu))
        contexts.append(window)
    fixed, pool = [], []
    for i in range(80):
        identity = f'probe{i}'; image(identity, 'probe')
        t = dict(task_id=f'conjunction:{identity}', family='conjunction', question=f'probe {i}', answers=['cat'])
        tasks[identity, t['task_id']] = dict(t, image_id=identity); pool.append(dict(image_id=identity, task_id=t['task_id']))
        if i < 64: fixed.append(pool[-1])
    anchors = []
    for i in range(6):
        identity = f'anchor{i}'; image(identity, 'anchor'); anchors.append(dict(image_id=identity, prompt=ANCHOR_PROMPT))
    cfg = dict(score_replay_tolerance=1e-5, credit_decay=.9, credit_floor=1e-3, max_solver_tokens=64,
               agreement_samples=5, entropy_center=.9, entropy_width=.35)
    worker = dict(arm, arm='fake', seed=seed)
    return dict(cfg=cfg, worker=worker, images=images, tasks=tasks, anchors=anchors, vocabulary=vocab,
                schedules=dict(contexts=contexts, probe_fixed=fixed, probe_pool=pool))


def fake_generative_prepared(arm, seed=7):
    prepared = fake_prepared(dict(arm, proposer='frozen', credit='paired'), seed)
    photo = dict(kind='photo', detections=[dict(id='a', label='cat', box=[.05, .1, .2, .3], score=.95),
                                           dict(id='b', label='dog', box=[.5, .5, .9, .9], score=.9)],
                 owl_max={'cat': .9, 'dog': .9, 'person': .01}, owl_counts={'cat': 1, 'dog': 1}, nearness={'a': 2., 'b': 10.})
    for row in prepared['images'].values():
        if row['split'] == 'train':
            row['facts'] = photo
    prepared['schedules']['contexts'] = [[dict(image_id=c['image_id']) for c in w] for w in prepared['schedules']['contexts']]
    prepared['anchors'] = [dict(a, prompt=REASON_PROMPT) for a in prepared['anchors']]
    prepared['worker'] = dict(arm, arm='fake', seed=seed)
    return prepared


def _fake_config():
    """A complete config around the toy bank, so option combinations pass the same validation as a release."""
    return dict(schema=SCHEMA, study=STUDY, total_windows=2, checkpoint_every_windows=1, checkpoint_windows=[2], solver_lr=2e-5,
                proposer_lr=2e-4, max_pixels=635904, max_solver_tokens=64, score_replay_tolerance=1e-5, answer_target_ending='chat_end',
                proposer_policy='independent_yes_no_v1', feedback='set_event_logmass', credit_decay=.9, credit_floor=1e-3,
                agreement_samples=5, entropy_center=.9, entropy_width=.35, on_nonfinite='fail', max_rollbacks=0,
                runtime_limit_seconds=600, distributed_world_size=1, bank_sha256='0' * 64, scientific_protocol_sha256='0' * 64)


def generative_self_check():
    import contextlib
    from .generative_window import collect_generative_window, DUPLICATE_PENALTY, K
    checked = 0
    from .question_grammar import FORMATS
    formats_seen, near_seen = Counter(), set()
    from .question_grammar import KIND_FAMILIES, REASONED_SUFFIX
    v3 = dict(assigned_families=True, anchor_source='reasoned', reasoned_per_family=4); v4 = dict(v3, near_miss=.4, type_baseline=True)
    v5 = dict(assigned_families=True, near_miss=.4, type_baseline=True, multi_step=True, solver_rl=dict(samples=4, kl=.04, tokens=64, multi_tokens=256))
    v6 = dict(v5, hard_types=True, sampled_learnability=True)
    v7 = dict(v6, solver_rl=dict(v6['solver_rl'], samples=5), open_questions=dict(tokens=256))
    from .question_grammar import HARD_FORMATS, MULTI_STEP, OPEN_SUFFIX, consensus, head, kind_families, open_answer, solver_question
    practice_seen, multi_seen, hard_seen, sampled_seen, open_seen = Counter(), Counter(), Counter(), Counter(), Counter()
    for proposer, anchor, formats, flags in (('generative_learned', 0., ['open'], {}), ('generative_frozen', 0., ['open'], {}),
                                             ('generative_learned', .2, list(FORMATS), {}), ('generative_learned', .4, list(FORMATS), v3),
                                             ('generative_learned', .4, list(FORMATS), v4), ('generative_learned', 0., list(FORMATS), v5),
                                             ('generative_frozen', 0., list(FORMATS), v5),
                                             ('generative_learned', 0., list(FORMATS), dict(v5, solver_rl=dict(v5['solver_rl'], kl=0.))),
                                             ('generative_learned', 0., list(FORMATS), v6), ('generative_frozen', 0., list(FORMATS), v6),
                                             ('generative_learned', 0., list(FORMATS), v7), ('generative_frozen', 0., list(FORMATS), v7)):
        arm = dict(name='fake', proposer=proposer, credit='learnability_alignment', targets='evidence', objective='set',
                   anchor_weight=anchor, anchors_per_update=2 if anchor else 0, probe_mode='fixed', seeds=[7])
        validate_arm(arm); prepared = fake_generative_prepared(arm); model = FakeModel(); bound = bind(model)
        prepared['cfg']['question_formats'] = formats; prepared['cfg'].update(flags)
        if flags.get('multi_step'):  # one chart per window, where the multi-step types apply
            for identity, row in prepared['images'].items():
                if row['split'] == 'train' and (identity.endswith('3') or identity.endswith('1') and flags.get('hard_types')):
                    row['facts'] = dict(kind='chart', table='Characteristic | Sales <0x0A> 2019 | 5 <0x0A> 2018 | 7 <0x0A> 2017 | 6')
                if row['split'] == 'train' and identity.endswith('2') and flags.get('hard_types'):  # a multi-series chart for 'chart gap'
                    row['facts'] = dict(kind='chart', table='Age | Men | Women <0x0A> 18-29 | 30.5 | 41 <0x0A> 30-49 | 22 | 22 <0x0A> 50+ | 12 | 15')
        open_image = lambda identity: contextlib.nullcontext(identity); guard = lambda: None; live = lambda *a, **k: None
        reasoned = flags.get('anchor_source') == 'reasoned'
        anchors = base_targets(model, prepared, open_image, guard, 'reasoned' if reasoned else 'anchor') if anchor else None
        if reasoned:
            fams = Counter(e['family'] for e in anchors.values())
            require(set(fams) <= set(REASONED_FAMILIES) and fams['absence'] == 4 and fams['count'] >= 1 and len({e['image_id'] for e in anchors.values() if e['family'] == 'absence'}) == 4
                    and all(e['kept'] == (e['final'] is not None and e['terminated']) and e['prompt'].endswith(REASONED_SUFFIX) for e in anchors.values() if e['kept'])
                    and 0 < sum(e['kept'] for e in anchors.values()) < len(anchors), 'reasoned pool: verified questions, kept only when the answer matches')
        if flags:
            validate_config(dict(_fake_config(), arms=[arm], **{k: v for k, v in flags.items()}))
        state = dict(rms2=0., windows=0); before_p = state_hash(model.capture_role('proposer', include_rng=False))
        rl = flags.get('solver_rl'); level = 2 if flags.get('hard_types') else bool(flags.get('multi_step')); kinds = kind_families(level)
        oq = flags.get('open_questions'); extra = ('ask',) if oq else ()
        for w in range(6 if flags.get('hard_types') else 4 if flags.get('multi_step') else 2):  # more windows where charts carry the multi-step types
            before_s = state_hash(model.capture_role('solver', include_rng=False))
            prior_scale = max(math.sqrt(state['rms2']), prepared['cfg']['credit_floor'])
            events = collect_generative_window(model, prepared, w, open_image, guard, live, state, bound, anchors)
            proposals = [e for e in events if e['kind'] == 'proposal']; done = events[-1]
            require(done['kind'] == 'window_complete' and len(proposals) == 4 * K, 'one proposal row per written line')
            require(done['credit_scale'] == prior_scale, 'alignment normalization uses only prior windows')
            for e in proposals:
                require((e['verdict'] == 'valid') == (e['answers'] is not None), 'answers only for verified questions')
                if e['verdict'] == 'valid':
                    require(0 <= e['learnability'] <= 1 and -1 <= e['alignment'] <= 1, 'bounded reward terms')
                for v, r in (('unsupported', -.5), ('malformed', -1.), ('off_type', -1.)):
                    if e['verdict'] == v:
                        credit = flags.get('near_miss', 0.) * e['near'] if v == 'unsupported' and flags.get('near_miss') else 0.
                        require(abs(e['reward'] - (r + credit - .25 * e['duplicate'])) < 1e-12 and credit < .5, 'declared invalid rewards')
                require((e['near'] is not None) == (e['verdict'] == 'unsupported' and bool(flags.get('near_miss'))), 'near-miss credit only when declared')
            if flags.get('near_miss'):
                near_seen.update(e['near'] for e in proposals if e['near'] is not None)
            baseline_group = 'assigned' if flags.get('type_baseline') else 'group'
            for e in proposals:
                others = [x for x in proposals if x is not e and x[baseline_group] == e[baseline_group]]
                raw_reward = lambda x: x['reward'] + DUPLICATE_PENALTY * x['duplicate']
                matching = any(x is not e and x['image'] == e['image'] and
                               (x['key'] == e['key'] if e['key'] else not x['key'] and x['text'] == e['text'])
                               for x in proposals)
                expected = raw_reward(e) - sum(map(raw_reward, others)) / len(others) - DUPLICATE_PENALTY * matching
                require(abs(e['advantage'] - expected) < 1e-12, 'individual baseline and marginal duplicate cost')
            if flags.get('assigned_families'):
                for g in {e['group'] for e in proposals}:
                    pair = [e for e in proposals if e['group'] == g]
                    require(len(pair) == 2 and pair[0]['assigned'] == pair[1]['assigned'] in kinds[prepared['images'][pair[0]['image_id']]['facts']['kind']] + extra,
                            'one assigned type per pair')
                for item in range(4):
                    n_types = len(kinds[prepared['images'][next(e['image_id'] for e in proposals if e['image'] == item)]['facts']['kind']])
                    require(len({e['assigned'] for e in proposals if e['image'] == item}) == (2 if oq else min(2, n_types)), 'two types per image')
                    require(not oq or [e['assigned'] for e in proposals if e['image'] == item][2:] == ['ask', 'ask'], 'the second pair asks open questions')
                require(all(e['verdict'] != 'valid' or e['spec']['family'] == ('chart' if e['assigned'].startswith('chart') else e['assigned'])
                            for e in proposals) and done['verdicts'].keys() == {'valid', 'unsupported', 'malformed', 'off_type'} | ({'open'} if oq else set()),
                        'valid lines are of the assigned type')
            else:
                require(all(e['assigned'] is None for e in proposals) and 'off_type' not in done['verdicts'], 'no assignment without the option')
            for e in proposals:
                if e['verdict'] == 'valid' and flags.get('sampled_learnability'):  # learnability from the Solver's own sampled answers
                    p = e['sampled_right'] / rl['samples']
                    require(type(e['sampled_right']) is int and 0 <= e['sampled_right'] <= rl['samples'] and e['p'] == p and 0 <= e['p_set'] <= 1
                            and abs(e['learnability'] - 4 * p * (1 - p)) < 1e-12
                            and abs(e['reward'] - (e['learnability'] * (1 + .5 * e['alignment']) - .25 * e['duplicate'])) < 1e-12,
                            'sampled learnability: p = right / G pays the writer')
                    sampled_seen['mixed' if 0 < p < 1 else 'uniform'] += 1
                elif e['verdict'] == 'open':  # open question: the strict majority of G sampled answers is the pseudo-answer
                    G = rl['samples']; agreed, n = consensus(e['sampled_answers'], G); q = n / G if agreed is not None else 0.
                    require(oq and e['assigned'] == 'ask' and e['family'] == 'open' and e['answers'] is None and len(e['sampled_answers']) == G
                            and e['consensus'] == agreed and e['sampled_right'] == n and e['p'] == q and e['alignment'] == 0. and e['cos'] is None
                            and abs(e['learnability'] - 4 * q * (1 - q)) < 1e-12 and abs(e['reward'] - (e['learnability'] - .25 * e['duplicate'])) < 1e-12,
                            'open questions: the majority share q pays the writer 4q(1-q)')
                    open_seen['mixed' if agreed is not None and q < 1 else 'unanimous' if agreed is not None else 'no_majority'] += 1
                else:
                    require('sampled_right' not in e and 'p_set' not in e and 'consensus' not in e, 'sampled learnability only when declared')
                if e['verdict'] == 'valid' and flags.get('hard_types') and head(e['spec']) in HARD_FORMATS:
                    hard_seen[head(e['spec'])] += 1
                if not flags.get('hard_types') and e['spec'] is not None:
                    require(head(e['spec']) not in HARD_FORMATS, 'harder chart types only when declared')
                if e['verdict'] == 'valid':
                    formats_seen[e['format']] += 1
                    require(e['format'] in formats or e['format'] == 'open', 'declared formats only')
                    if e['format'] == 'mc':
                        require(e['answers'][0] in 'ABCD' and "option's letter" in e['question'], 'letter answers for multiple choice')
            examples = [e for e in events if e['kind'] == 'solver_example']
            require(all(e['question'] in {p['question'] for p in proposals if p['verdict'] == 'valid'} for e in examples),
                    'the Solver is taught only verified Proposer questions')
            require(len([e for e in events if e['kind'] == 'anchor_example']) == (2 * done['solver_updates'] if anchor else 0),
                    'anchors per committed teaching update')
            if flags.get('multi_step'):
                multi_seen.update(e['family'] for e in proposals if e['verdict'] == 'valid' and e['family'] in MULTI_STEP)
            samples = [e for e in events if e['kind'] == 'solver_sample']
            if rl:
                require(not examples and done['practice']['samples'] == len(samples), 'practice replaces imitation')
                valid_q = {p['question'] for p in proposals if p['verdict'] == 'valid' or p['verdict'] == 'open' and p['consensus'] is not None}
                agreed = {}  # the first open line with this question on the image (later repeats are not practised)
                for p in proposals:
                    if p['verdict'] == 'open':
                        agreed.setdefault((p['image_id'], p['question']), p['consensus'])
                for u in (0, 1):
                    rows = [e for e in samples if e['update'] == u]
                    for item in {e['item'] for e in rows}:
                        group = [e for e in rows if e['item'] == item]
                        mean = sum(e['reward'] for e in group) / len(group)
                        require(len(group) == rl['samples'] and len({e['question'] for e in group}) == 1 and group[0]['question'] in valid_q,
                                'G samples per taught question')
                        require(all(e['reward'] in (0., 1.) and abs(e['advantage'] - (e['reward'] - mean)) < 1e-12
                                    and (e['terminated'] or e['reward'] == 0.)
                                    and e['budget'] == (oq['tokens'] if e['family'] == 'open' else rl['multi_tokens'] if e['family'] in MULTI_STEP else rl['tokens'])
                                    for e in group), 'binary verified reward, group baseline, cut answers earn nothing, declared budgets')
                        if group[0]['family'] == 'open':  # rewarded for stating the pseudo-answer of the measurement samples
                            require(all(e['reward'] == float(e['terminated'] and open_answer(e['text']) == agreed[e['image_id'], e['question']]) for e in group),
                                    'open practice: reward 1 for a complete answer stating the pseudo-answer')
                            practice_seen['open_mixed' if len({e['reward'] for e in group}) > 1 else 'open_uniform'] += 1
                        require(all(('summed_logp' in e) == (rl['kl'] > 0 or e['advantage'] != 0) for e in group), 'backward exactly on active samples')
                        require(all(e['kl'] is None if rl['kl'] == 0 else e['kl'] >= -1e-12 for e in group if 'summed_logp' in e), 'non-negative KL estimate')
                    if flags.get('sampled_learnability'):  # per image, the u-th distinct valid question in order of learnability
                        expected = []
                        for image in range(4):
                            own, seen = [], set()
                            for e in proposals:
                                if e['image'] == image and (e['verdict'] == 'valid' or e['verdict'] == 'open' and e['consensus'] is not None) and e['key'] not in seen:
                                    own.append(e); seen.add(e['key'])
                            own.sort(key=lambda e: -e['learnability'])
                            if own:
                                expected.append(own[u % len(own)]['question'])
                        practised = [next(e['question'] for e in rows if e['item'] == i) for i in sorted({e['item'] for e in rows})]
                        require(practised == expected, 'practice takes the most mixed valid question of each image first')
                    steps = [e for e in events if e['kind'] == 'solver_step' and e['update'] == u]
                    skips = [e for e in events if e['kind'] == 'solver_skip' and e['update'] == u]
                    require(len(steps) + len(skips) == 1 and (bool(steps) == any('summed_logp' in e for e in rows)), 'one step per update with an active sample')
                practice_seen.update(('mixed' if len({e['reward'] for e in samples if (e['update'], e['item']) == g}) > 1 else 'uniform')
                                     for g in {(e['update'], e['item']) for e in samples})
                practice_seen.update(f'reward{int(e["reward"])}' for e in samples)
                practice_seen.update('cut' for e in samples if not e['terminated'])
                for e in samples:
                    require(e['text'] and e['question'] and solver_question(dict(question=e['question'], format=e['format'])), 'practice prompt')
            else:
                require(not samples and 'practice' not in done, 'no practice without the option')
            after_s = state_hash(model.capture_role('solver', include_rng=False))
            require((after_s != before_s) == (done['solver_updates'] > 0), 'the Solver changes exactly when it steps')
            if reasoned:
                require(all(anchors[e['key']]['kept'] and e['family'] == anchors[e['key']]['family'] for e in events if e['kind'] == 'anchor_example'),
                        'reasoned anchors are kept solutions')
        after_p = state_hash(model.capture_role('proposer', include_rng=False))
        require((after_p != before_p) == (proposer == 'generative_learned'), 'only the learned generating Proposer changes')
        checked += 1
    require(.5 in near_seen, 'near-miss partial credit reaches the reward: ' + str(near_seen))  # zero cases: question_grammar self-check
    require(practice_seen['mixed'] and practice_seen['uniform'] and practice_seen['reward1'] and practice_seen['reward0'] and practice_seen['cut'],
            'practice sees mixed and uniform groups, right, wrong and cut answers: ' + str(practice_seen))
    require(multi_seen, 'multi-step questions reach the Solver (each type is verified in question_grammar): ' + str(multi_seen))
    require(set(hard_seen) == set(HARD_FORMATS), 'every harder chart type is written and verified: ' + str(hard_seen))
    require(sampled_seen['mixed'] and sampled_seen['uniform'], 'sampled learnability sees mixed and uniform questions: ' + str(sampled_seen))
    require(open_seen['mixed'] and open_seen['unanimous'] and open_seen['no_majority'] and practice_seen['open_mixed'],
            'open questions: mixed, unanimous and no-majority questions, mixed open practice: ' + str(open_seen) + str(practice_seen))
    require(formats_seen['mc'] and formats_seen['yesno'] and formats_seen['open'], 'all three formats reach the Solver: ' + str(formats_seen))
    return checked


def self_check():
    """Every arm runs two windows on the toy model; structural invariants are asserted."""
    import contextlib
    from itertools import product
    checked = 0
    for proposer, credit, targets, probe_mode, anchor in product(PROPOSERS, CREDITS, TARGETS, PROBE_MODES, (0., .2)):
        if proposer.startswith('generative') or credit == 'learnability_alignment' or (proposer != 'learned' and credit != 'paired'):
            continue
        arm = dict(name='fake', proposer=proposer, credit=credit, targets=targets, objective='set', anchor_weight=anchor,
                   anchors_per_update=2 if anchor else 0, probe_mode=probe_mode, seeds=[7])
        validate_arm(arm); prepared = fake_prepared(arm); model = FakeModel(); bound = bind(model)
        open_image = lambda identity: contextlib.nullcontext(identity)
        guard = lambda: None; live = lambda *a, **k: None
        self_targets = base_targets(model, prepared, open_image, guard, 'self') if targets == 'self_greedy' else None
        anchor_targets = base_targets(model, prepared, open_image, guard, 'anchor') if anchor else None
        state = dict(rms2=0., windows=0); before_p = state_hash(model.capture_role('proposer', include_rng=False))
        for w in range(2):
            events = collect_window(model, prepared, w, open_image, guard, live, state, bound, self_targets, anchor_targets)
            kinds = [e['kind'] for e in events]; complete = events[-1]
            require(complete['kind'] == 'window_complete' and kinds.count('proposal') == 8 and kinds.count('probe_score') == (64 if credit == 'alignment' else 192)
                    and kinds.count('solver_step') == 2 * (1 if credit == 'alignment' else 2)
                    and kinds.count('anchor_example') == (2 * (2 if credit == 'alignment' else 4) if anchor else 0)
                    and kinds.count('proposer_score') == (0 if proposer == 'uniform' else 48 if credit == 'entropy' else 16)
                    and (1 <= kinds.count('solver_samples') <= 8 if (targets == 'majority' or credit == 'entropy') else kinds.count('solver_samples') == 0),
                    'complete window population: ' + json.dumps(dict(arm, kinds=dict(Counter(kinds)))))
            require(model.steps == dict(solver=2 * (w + 1), proposer=(w + 1) * (proposer == 'learned')), 'two committed updates per window')
            selected = [e for e in events if e['kind'] == 'solver_example']
            if targets == 'self_greedy':
                require(all(e['answers'] == [self_targets[e['image_id'] + '|' + e['task_id']]] for e in selected), 'format-only targets are the base answers')
            elif targets == 'majority':
                drawn = {(e['image_id'], e['task_id']): e['majority'] for e in events if e['kind'] == 'solver_samples'}
                require(all(e['answers'] == [drawn[e['image_id'], e['task_id']]] for e in selected)
                        and all(0 <= e['entropy_reward'] <= 1 for e in events if e['kind'] == 'solver_samples'), 'regenerated majority targets')
            else:
                require(all(e['answers'] == prepared['tasks'][e['image_id'], e['task_id']]['answers'] for e in selected), 'evidence targets are the supported sets')
            if proposer == 'uniform':
                require(all(len(set(e['probabilities'])) == 1 for e in events if e['kind'] == 'proposal'), 'uniform menu draws')
            if credit == 'paired_sign':
                require(complete['credit_signal'] in (-1, 0, 1), 'sign credit')
            if credit == 'paired_normalized' and w == 1:
                require(complete['credit_scale'] >= 1e-3 and state['rms2'] > 0, 'running scale from the first window')
            if credit == 'entropy':
                require(complete['credit_signal'] is None and all(-1 < e['coefficient'] < 1 for e in events if e['kind'] == 'proposer_score'), 'advantage-weighted menu gradient')
            if credit == 'alignment':
                require(complete['commit_branch'] is None and all(-1 <= u <= 1 for u in complete['utilities']), 'cosine alignment credit, both batches committed')
            else:
                require(complete['commit_branch'] in (0, 1), 'coin commit')
            if probe_mode == 'pool':
                starts = [e for e in events if e['kind'] == 'window_start']
                require(len({a['task_id'] for a in starts[0]['probes']}) == 64, 'sixty-four pool probes')
        after_p = state_hash(model.capture_role('proposer', include_rng=False))
        require((after_p != before_p) == (proposer == 'learned'), 'only the learned Proposer changes')
        checked += 1
    # Pool draws differ between windows, fixed probes do not; coin commits are seed-addressed.
    p = fake_prepared(dict(name='x', proposer='frozen', credit='paired', targets='evidence', objective='set', anchor_weight=0.,
                           anchors_per_update=0, probe_mode='pool', seeds=[7]))
    require(window_probes(p, 0) != window_probes(p, 1) and window_probes(p, 0) == window_probes(p, 0), 'seeded probe draws')
    return dict(status='PASS', arms_checked=checked, generative_arms_checked=generative_self_check(), windows_per_arm=2, gpu_calls=0)


DIST_ARMS = [dict(name='paired', proposer='learned', credit='paired', targets='evidence', anchor_weight=0., anchors_per_update=0, probe_mode='fixed'),
             dict(name='normalized', proposer='learned', credit='paired_normalized', targets='evidence', anchor_weight=0., anchors_per_update=0, probe_mode='pool'),
             dict(name='alignment', proposer='learned', credit='alignment', targets='evidence', anchor_weight=0., anchors_per_update=0, probe_mode='pool'),
             dict(name='entropy', proposer='learned', credit='entropy', targets='majority', anchor_weight=0., anchors_per_update=0, probe_mode='fixed'),
             dict(name='uniform_anchored', proposer='uniform', credit='paired', targets='self_greedy', anchor_weight=.2, anchors_per_update=2, probe_mode='fixed'),
             dict(name='frozen', proposer='frozen', credit='paired', targets='evidence', anchor_weight=0., anchors_per_update=0, probe_mode='fixed'),
             dict(name='generative', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=.2,
                  anchors_per_update=2, probe_mode='fixed'),
             dict(name='generative_v3', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=.4,
                  anchors_per_update=2, probe_mode='fixed', flags=dict(assigned_families=True, anchor_source='reasoned', reasoned_per_family=4)),
             dict(name='generative_v4', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=.4,
                  anchors_per_update=2, probe_mode='fixed', flags=dict(assigned_families=True, anchor_source='reasoned', reasoned_per_family=4, near_miss=.4, type_baseline=True)),
             dict(name='generative_v5', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=0.,
                  anchors_per_update=0, probe_mode='fixed', flags=dict(assigned_families=True, near_miss=.4, type_baseline=True, multi_step=True,
                                                                       solver_rl=dict(samples=4, kl=.04, tokens=64, multi_tokens=256))),
             dict(name='generative_v6', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=0.,
                  anchors_per_update=0, probe_mode='fixed', flags=dict(assigned_families=True, near_miss=.4, type_baseline=True, multi_step=True,
                                                                       solver_rl=dict(samples=4, kl=.04, tokens=64, multi_tokens=256),
                                                                       hard_types=True, sampled_learnability=True)),
             dict(name='generative_v7', proposer='generative_learned', credit='learnability_alignment', targets='evidence', anchor_weight=0.,
                  anchors_per_update=0, probe_mode='fixed', flags=dict(assigned_families=True, near_miss=.4, type_baseline=True, multi_step=True,
                                                                       solver_rl=dict(samples=5, kl=.04, tokens=64, multi_tokens=256),
                                                                       hard_types=True, sampled_learnability=True, open_questions=dict(tokens=256)))]


def _toy_run(arm, dist=None, windows=2):
    import contextlib
    flags = arm.get('flags', {}); arm = dict({k: v for k, v in arm.items() if k != 'flags'}, objective='set', seeds=[7])
    generative = arm['proposer'].startswith('generative')
    prepared = fake_generative_prepared(arm) if generative else fake_prepared(arm); model = FakeModel(); bound = bind(model)
    prepared['cfg'].update(flags)
    open_image = lambda identity: contextlib.nullcontext(identity)
    guard = lambda: None; live = lambda *a, **k: None
    targets = base_targets(model, prepared, open_image, guard, 'self', dist) if arm['targets'] == 'self_greedy' else None
    kind = 'reasoned' if flags.get('anchor_source') == 'reasoned' else 'anchor'
    anchors = base_targets(model, prepared, open_image, guard, kind, dist) if arm['anchor_weight'] else None
    state = dict(rms2=0., windows=0); summary = []
    for w in range(windows):
        if generative:
            from .generative_window import collect_generative_window
            events = collect_generative_window(model, prepared, w, open_image, guard, live, state, bound, anchors, dist)
            c = events[-1]
            summary.append(dict(delta=c['mean_reward'], commit=c['verdicts'], probes=[e['reward'] for e in events if e['kind'] == 'proposal'] + [0.],
                                kinds=dict(Counter(e['kind'] for e in events))))
            continue
        events = collect_window(model, prepared, w, open_image, guard, live, state, bound, targets, anchors, dist)
        c = events[-1]
        summary.append(dict(delta=c['delta'], commit=c['commit_branch'], probes=[e['score'] for e in events if e['kind'] == 'probe_score'],
                            kinds=dict(Counter(e['kind'] for e in events))))
    params = {r: {n: p.detach().clone() for n, p in model.named[r]} for r in model.named}
    return params, summary


def _dist_worker(rank, world, port, out):
    import torch
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist = Dist(backend='gloo', timeout_seconds=300)
    try:
        results = {}
        for arm in DIST_ARMS:
            params, summary = _toy_run(arm, dist)
            results[arm['name']] = ({r: {n: v.tolist() for n, v in d.items()} for r, d in params.items()}, summary)
        if rank == 0:
            torch.save(results, out)
    finally:
        dist.close()


def distributed_self_check(world=4):
    """Serial and world-rank runs of every arm family give the same parameters, credits and probe scores."""
    import tempfile
    import torch
    import torch.multiprocessing as mp
    out = Path(tempfile.mkdtemp()) / 'dist.pt'
    mp.spawn(_dist_worker, args=(world, 29500 + os.getpid() % 1000, str(out)), nprocs=world, join=True)
    dist_results = torch.load(out)
    worst = 0.
    for arm in DIST_ARMS:
        params, summary = _toy_run(arm)
        d_params, d_summary = dist_results[arm['name']]
        for r in params:
            for n, v in params[r].items():
                worst = max(worst, float((v - torch.tensor(d_params[r][n], dtype=v.dtype)).abs().max()))
        for s, ds in zip(summary, d_summary):
            require(s['commit'] == ds['commit'] and s['kinds'] == ds['kinds'], 'same commits and event population: ' + arm['name'])
            require(abs(s['delta'] - ds['delta']) < 1e-9 and max(abs(a - b) for a, b in zip(s['probes'], ds['probes'])) < 1e-9,
                    'same credit and probe scores: ' + arm['name'])
    require(worst < 1e-9, f'same final parameters (max abs diff {worst})')
    return dict(status='PASS', world=world, arms=[a['name'] for a in DIST_ARMS], max_parameter_difference=worst)


def main():
    p = argparse.ArgumentParser(); p.add_argument('project', type=Path, nargs='?'); p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--index', type=int); p.add_argument('--stop-window', type=int); p.add_argument('--resume-checkpoint', type=Path)
    p.add_argument('--resume-sha256'); p.add_argument('--self-check', action='store_true'); p.add_argument('--dist-self-check', type=int, default=0); p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--path-mappings', type=Path)
    a = p.parse_args()
    if a.self_check:
        print(json.dumps(self_check(), sort_keys=True)); return
    if a.dist_self_check:
        print(json.dumps(distributed_self_check(a.dist_self_check), sort_keys=True)); return
    require(a.project is not None and a.root is not None and a.index is not None, 'project, root and worker index')
    if a.prepare_only:
        print(json.dumps(prepare(a.root, a.index, read(a.path_mappings) if a.path_mappings else None)['receipt'], sort_keys=True, default=str))
    else:
        run(a.project, a.root, a.index, a.stop_window, a.resume_checkpoint, a.resume_sha256)


if __name__ == '__main__':
    main()
