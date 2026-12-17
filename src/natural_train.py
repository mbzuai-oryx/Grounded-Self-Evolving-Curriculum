"""Matched natural-image teaching from a frozen partial-evidence task bank.

No detector or evaluation annotation is loaded here. A proposer adapter chooses
among compiler-produced questions; support remains fallible external evidence.
Historical progress studies use matched shadow updates and immutable probes.
The separately guarded deficit curriculum instead commits its selected batch
and teaches the proposer with complete, incoming question-local mass deficits.
Frozen-policy deployment keeps incoming policy scoring and solver updates,
after a separate native equivalence prefix and explicit mixed-role restoration.
Importance sampling retains the uniform-menu raw solver gradient in expectation
and trains its proposal from unclipped per-question gradient second moments.
"""

import argparse
from collections import Counter
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
import unicodedata

from .natural_evidence import Query, certificates, question
from .verified_train import (Model, address_seed, authenticate, require, save_json,
                             sha, solver_prompt, state_hash, PACKET_REWARD_STUDIES,
                             SEMANTIC_TEACHER_STUDY, SEMANTIC_FULL_CREDIT_STUDY,
                             SEMANTIC_FAMILY_CONTROL_STUDY,
                             SEMANTIC_ORIGINAL_ADMISSION_SHA, semantic_teacher_config,
                             CONJUNCTION_TEACHER_STUDY, CONJUNCTION_TEACHER_SCHEMA,
                             conjunction_teacher_config, CONJUNCTION_COVERAGE_STUDY,
                             CONJUNCTION_HORIZON_STUDY, CONJUNCTION_DEFICIT_STUDY, CONJUNCTION_DEPLOYMENT_STUDY,
                             CONJUNCTION_IMPORTANCE_STUDY, CONJUNCTION_REPEAT_STUDY, CONJUNCTION_SCALE_STUDY,
                             CONJUNCTION_ORIGINAL_BANK_SHA, CONJUNCTION_ORIGINAL_ADMISSION_SHA)


OBJECTIVES = ('single', 'set')
PROPOSERS = ('frozen', 'learned')
FAMILIES = ('any_count', 'region_count', 'left_of', 'above')
CONFIRMATION_SCHEMA = 'natural-teaching-confirmation-v1'
SPARSE_SCHEMA = 'natural-sparse-teaching-v1'
CONFIRMATION_SEEDS = (2026091906, 2026091907)


SCOPED_SCHEMA = 'scoped-instance-teaching-v1'


# Separate prospective packet learning. All original schemas remain unchanged.
PACKET_SCHEMA = 'scoped-packet-teaching-v1'
PACKET_SEEDS = (2026092001, 2026092002)
CONJUNCTION_SEEDS = (2026092012, 2026092013, 2026092014)


def importance_workers(checkpoint_hashes, repeat=False):
    return [dict(objective='set', proposer='learned' if arm == 'learned_importance' else 'frozen',
                 importance_arm=arm, seed=seed, source_worker=i,
                 source_checkpoint_sha256=checkpoint_hashes[i])
            for arm in (('uniform',) if repeat else ('learned_importance', 'frozen_importance', 'uniform'))
            for i, seed in enumerate(CONJUNCTION_SEEDS)]


def importance_policy(scores, epsilon=.25):
    """Full-support proposal over the existing, possibly unequal-size menus."""
    require(2 <= len(scores) <= 4 and epsilon == .25
            and all(math.isfinite(x) for x in scores), 'finite original importance menu')
    normalizer = logsumexp(scores)
    softmax = [math.exp(x-normalizer) for x in scores]
    uniform = 1. / len(scores)
    probabilities = [epsilon*uniform+(1.-epsilon)*p for p in softmax]
    require(abs(math.fsum(probabilities)-1.) <= 1e-14
            and min(probabilities) >= epsilon*uniform, 'normalized exploration mixture')
    return softmax, probabilities


def importance_actor_coefficients(softmax, probabilities, selected, norm_squared, scale):
    """Detached coefficients for -E[(u/pi)^2 ||g||^2 grad log pi]/scale.

    The outer four-image mean is applied by the caller. All menu logits must
    replay: the mixture normalizer does not cancel as it does for paired credit.
    """
    require(len(softmax) == len(probabilities) and 2 <= len(softmax) <= 4
            and type(selected) is int and 0 <= selected < len(softmax)
            and math.isfinite(norm_squared) and norm_squared >= 0.
            and math.isfinite(scale) and scale >= 1e-12, 'finite raw gradient and predictable scale')
    uniform = 1. / len(softmax)
    require(all(math.isfinite(p) and p >= 0 for p in softmax)
            and abs(math.fsum(softmax)-1.) <= 1e-14
            and all(abs(pi-(.25*uniform+.75*p)) <= 1e-14
                    for pi, p in zip(probabilities, softmax)), 'exact importance mixture chain')
    weight = uniform / probabilities[selected]
    second_moment = weight*weight*norm_squared
    chain = .75*softmax[selected]/probabilities[selected]
    coefficients = [-second_moment/scale*chain*((j == selected)-p)
                    for j, p in enumerate(softmax)]
    require(all(math.isfinite(c) for c in coefficients)
            and abs(math.fsum(coefficients)) <= 1e-10*max(1., second_moment/scale),
            'finite full-menu actor derivative with zero coefficient sum')
    return dict(importance_weight=weight, corrected_norm_squared=second_moment,
                mixture_chain=chain, coefficients=coefficients)


def accumulate_importance_gradient(model, accumulator, coefficient):
    """Measure an unweighted complete-question gradient, then add its IS weight.

    A single FP32 LoRA buffer is retained; neither a graph nor per-answer norm is
    substituted for the complete-question gradient. Adam/clipping run only once
    after all four independent image contributions have been accumulated.
    """
    require(model.role == 'solver' and not model.graph_live
            and len(accumulator) == len(model.named['solver'])
            and math.isfinite(coefficient) and 0 < coefficient <= 1.,
            'released raw solver gradient and bounded batch importance weight')
    torch = model.torch
    own = {id(p) for _, p in model.named['solver']}
    require(all(p.grad is None for p in model.model.parameters() if id(p) not in own),
            'no proposer or backbone contribution to importance norm')
    squares = []
    with torch.no_grad():
        for (_, parameter), total in zip(model.named['solver'], accumulator):
            gradient = parameter.grad
            require(gradient is not None and gradient.shape == parameter.shape
                    and gradient.dtype == parameter.dtype == total.dtype == torch.float32
                    and total.shape == parameter.shape and total.device == parameter.device
                    and bool(torch.isfinite(gradient).all()), 'complete finite FP32 raw gradient')
            squares.append(float(gradient.double().square().sum()))
            total.add_(gradient, alpha=coefficient)
    norm_squared = math.fsum(squares)
    require(math.isfinite(norm_squared) and norm_squared >= 0., 'finite complete raw LoRA norm')
    model.model.zero_grad(set_to_none=True)
    return norm_squared


def prepare_importance(root, index, path_mappings=None, check_images=True):
    """Admit the original public schedule and the three closed S384/P0 parents."""
    from .natural_sparse import validate_conjunction_learning_bank
    root = Path(root); cfg = json.loads((root/'config.json').read_text())
    mappings = dict(path_mappings or {})
    repeat = cfg['study'] == CONJUNCTION_REPEAT_STUDY
    require(conjunction_teacher_config(cfg) and cfg['study'] in (CONJUNCTION_IMPORTANCE_STUDY, CONJUNCTION_REPEAT_STUDY),
            'separate importance or uniform-repeat contract')
    require(type(index) is int and index in range(3 if repeat else 9), 'complete fixed study roster')
    def local(value):
        path = Path(value)
        require(path.is_absolute() and all(Path(a).is_absolute() and Path(b).is_absolute()
                for a,b in mappings.items()), 'absolute explicit dependency mappings')
        matches = [(Path(a),Path(b)) for a,b in mappings.items() if path == Path(a) or Path(a) in path.parents]
        require(len(matches) <= 1, 'unambiguous dependency mapping')
        return matches[0][1]/path.relative_to(matches[0][0]) if matches else path
    def pinned(directory, name, digest):
        require(sha(directory/name) == digest, 'literal importance dependency '+name)
        return json.loads((directory/name).read_text())
    original = local(cfg['source_original_training_root'])
    original_cfg = pinned(original, 'config.json', cfg['source_original_config_sha256'])
    for key in ('schema','model','bank_sha256','source_bank_sha256','source_native_audit_sha256',
                'solver_lr','proposer_lr','answer_target_ending','max_solver_tokens','max_pixels',
                'score_replay_tolerance','proposer_policy','source_data_root'):
        require(cfg[key] == original_cfg[key], 'unchanged public bank/model/supervision '+key)
    bank = pinned(root, 'bank.json', cfg['bank_sha256'])
    image_root = local(cfg['source_data_root'])
    # This existing validator verifies the full source bank and selected pixels.
    # Feedback metadata is authenticated, then excluded from every runtime call.
    images,tasks,schedules,_,bank_receipt = validate_conjunction_learning_bank(
        root, bank, dict(original_cfg, source_data_root=str(image_root)))
    # Path mappings resolve bytes; they never change a scientific receipt's
    # declared dependency identity between local qualification and native runs.
    bank_receipt = dict(bank_receipt,source_data_root=cfg['source_data_root'])
    schedules = [dict(window=i, contexts=w['contexts'], probes=[]) for i,w in enumerate(schedules)]
    identities = {c['image_id'] for w in schedules for c in w['contexts']}
    require(len(schedules) == 64 and len(identities) == 256
            and all(len(w['contexts']) == 4 for w in schedules), 'complete original teaching population')
    images = {i:r for i,r in images.items() if i in identities}
    tasks = {k:t for k,t in tasks.items() if k[0] in identities}
    require(sum(len(c['task_ids']) for w in schedules for c in w['contexts']) == 851,
            'all original unequal-size question menus, no feedback or outcome selection')
    for window in schedules:
        for context in window['contexts']:
            require(images[context['image_id']]['split'] == 'train', 'training-only importance actions')
            conjunction_candidates([tasks[context['image_id'],t] for t in context['task_ids']])
    source = local(cfg['source_training_root'])
    source_cfg = pinned(source, 'config.json', cfg['source_training_config_sha256'])
    admission = pinned(source, 'training_admission.json', cfg['training_admission_sha256'])
    caps = pinned(source, 'checkpoint_admission.json', cfg['checkpoint_admission_sha256'])
    closure = pinned(source, 'source_hold_closure.json', cfg['source_training_closure_sha256'])
    require(admission['status'] == caps['status'] == 'PASS' and closure['status'] == 'CLOSED_UNCHANGED'
            and admission['complete_new_workers'] == caps['complete_new_workers'] == 3
            and admission['checkpoint_admission_sha256'] == cfg['checkpoint_admission_sha256']
            and closure['training_admission_sha256'] == cfg['training_admission_sha256']
            and closure['checkpoint_admission_sha256'] == cfg['checkpoint_admission_sha256']
            and admission['config_sha256'] == caps['config_sha256'] == cfg['source_training_config_sha256']
            and admission['freeze_sha256'] == caps['freeze_sha256'] == closure['freeze_sha256']
            and source_cfg['study'] == CONJUNCTION_DEPLOYMENT_STUDY
            and source_cfg['model'] == cfg['model'], 'closed complete P0 deployment parents')
    hashes = [row['checkpoint_sha256'] for row in caps['new_workers']]
    roster = importance_workers(hashes, repeat=repeat)
    require(cfg['phase_workers'] == {'pilot':roster,'qualify':[]} and cfg['executed_indices'] == list(range(len(roster))),
            'three arms by all three paired seeds, no worker aliases')
    worker = roster[index]; i = worker['source_worker']
    row = caps['new_workers'][i]; admitted = admission['new_workers'][i]
    require(row['worker'] == admitted['worker'] == i and row['seed'] == admitted['seed'] == worker['seed']
            and row['deployment_arm'] == admitted['deployment_arm'] == 'frozen_p0'
            and row['logical_steps'] == dict(solver=384,proposer=0)
            and row['roles']['solver']['optimizer_states'] == 64
            and row['roles']['proposer']['optimizer_states'] == 0,
            'same admitted solver384 and original proposer0 for every arm')
    output = source/'outputs'/str(i)
    for name, extension in (('checkpoint','.pt'),('complete','.json'),('records','.jsonl'),('entry','.json')):
        require(row[name+'_sha256'] == admitted[name+'_sha256'] == sha(output/(name+extension)),
                'complete literal parent artifact '+name)
    parent = dict(source_worker=i, seed=worker['seed'], checkpoint_path=str(output/'checkpoint.pt'),
        checkpoint_sha256=row['checkpoint_sha256'], complete_sha256=row['complete_sha256'],
        records_sha256=row['records_sha256'], config_sha256=row['config_sha256'],
        freeze_sha256=row['freeze_sha256'], bank_sha256=row['bank_sha256'], job_id=row['job_id'],
        role_hashes=row['final_roles'], parameter_hashes=row['final_parameter_hashes'],
        rng_sha256=row['final_rng_sha256'], logical_steps=row['logical_steps'], source_calls=row['new_run_calls'])
    settings = dict(windows=64,updates_per_window=2,batch_size=4,probe_size=0,
                    runtime_limit_seconds=cfg['runtime_limit_seconds'])
    receipt = dict(schema=('natural-uniform-repeat-batch-bank-admission-v1' if repeat
                           else 'natural-importance-bank-admission-v1'),status='PASS',
        bank_sha256=cfg['bank_sha256'],source_original_config_sha256=cfg['source_original_config_sha256'],
        source_training_config_sha256=cfg['source_training_config_sha256'],
        training_admission_sha256=cfg['training_admission_sha256'],checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'],
        source_training_closure_sha256=cfg['source_training_closure_sha256'],
        schedules_sha256=canonical_hash(schedules),image_manifest_sha256=canonical_hash(images),
        source_bank_receipt_sha256=canonical_hash(bank_receipt),training_images=256,training_questions=851,
        source_data_root=cfg['source_data_root'],images_checked=320,feedback_images_used=0,references_loaded=False,
        check_images_argument_does_not_disable_canonical_validation=True)
    return dict(cfg=cfg,worker=worker,parent=parent,images=images,tasks=tasks,schedules=schedules,
                settings=settings,receipt=receipt,image_root=image_root)


def restore_importance_parent(model, parent):
    require(sha(parent['checkpoint_path']) == parent['checkpoint_sha256'], 'parent bytes before deserialization')
    value = model.torch.load(parent['checkpoint_path'],map_location='cpu',weights_only=False)
    require(value['model'] == model.spec and value['qualification'] is False
            and value['study'] == CONJUNCTION_DEPLOYMENT_STUDY
            and value['deployment_arm'] == 'frozen_p0' and set(value['roles']) == {'solver','proposer'},
            'complete admitted deployed P0 checkpoint')
    for key in ('config_sha256','freeze_sha256','bank_sha256','job_id'):
        require(value[key] == parent[key], 'parent payload binding '+key)
    require(value['calls'] == parent['source_calls'], 'literal parent physical history')
    for role in ('proposer','solver'):
        state = value['roles'][role]
        require(state['role'] == role and state['step'] == parent['logical_steps'][role]
                and state_hash(state['parameters']) == parent['parameter_hashes'][role]
                and state_hash({k:v for k,v in state.items() if k != 'rng'}) == parent['role_hashes'][role]
                and state_hash(state['rng']) == parent['rng_sha256'], 'exact full role/Adam/RNG source')
        model.restore_role(state)
    require(model.steps == dict(solver=384,proposer=0) and not model.optimizers['proposer'].state
            and len(model.optimizers['solver'].state) == 64 and all(v == 0 for v in model.calls.values())
            and all(state_hash(model.capture_role(r)) == state_hash(value['roles'][r]) for r in model.named),
            'complete inherited solver optimizer and empty proposer optimizer, zero new calls')
    return value


def collect_importance_step(model, prepared, window, update, scale, emit, live, guard, open_image, first_draws=None):
    """Shared S update; the separate repeat study reuses its first selected batch."""
    cfg, worker = prepared['cfg'], prepared['worker']
    tasks, images = prepared['tasks'], prepared['images']
    w = window['window']; step_index = 2*w+update
    learned = worker['importance_arm'] == 'learned_importance'
    uniform_arm = worker['importance_arm'] == 'uniform'
    repeat = cfg['study'] == CONJUNCTION_REPEAT_STUDY
    require((uniform_arm and not learned and worker['proposer'] == 'frozen'
             and (first_draws is None if update == 0 else isinstance(first_draws,list) and len(first_draws) == 4))
            if repeat else first_draws is None, 'explicit repeat-only first-batch handoff')
    require(update in (0,1) and len(window['contexts']) == 4
            and (scale is None if step_index == 0 else math.isfinite(scale) and scale >= 1e-12),
            'fresh solver step and previous-step-only common scale')
    scale_before = scale
    expected = dict.fromkeys(model.calls,0); start_calls = dict(model.calls)
    tokens = dict(generation=0,solver_sequence=0,solver_backward=0,proposer_sequence=0,proposer_backward=0)
    metadata = {}; sequence_position = 0; residual = 0.; menus = []
    def roles():
        return {r:state_hash(model.capture_role(r,include_rng=False)) for r in model.named}
    def record_sequence(row):
        nonlocal sequence_position
        identity = metadata['image_id']; image = images[identity]
        emit('sequence',window=w,update=update,step_index=step_index,sequence_position=sequence_position,
             **metadata,image_sha256=image['image_sha256'],image_rgb_sha256=image['image_rgb_sha256'],**row)
        sequence_position += 1
    model.signal_recorder = record_sequence
    incoming = roles()
    emit('step_start',window=w,update=update,step_index=step_index,contexts=window['contexts'],
         scale_before=scale_before,incoming_roles=incoming,logical_steps=dict(model.steps),calls=dict(model.calls))
    for item, context in enumerate(window['contexts']):
        guard(); identity = context['image_id']
        candidates = conjunction_candidates([tasks[identity,t] for t in context['task_ids']])
        metadata = dict(stage='incoming_policy',item=item,image_id=identity)
        live('incoming_policy',window=w,update=update,step_index=step_index,item=item)
        if uniform_arm:
            prompts = []; completions = []; menu_lp = []; scores = []
            softmax = None; probabilities = [1./len(candidates)]*len(candidates)
        else:
            with open_image(identity) as image:
                prompts,completions,menu_lp,scores = semantic_candidate_scores(
                    model,image,candidates,guard,conjunction_candidate_prompt)
            softmax, probabilities = importance_policy(scores,cfg['importance_epsilon'])
            expected['sequence'] += 2*len(candidates); tokens['proposer_sequence'] += 2*len(candidates)
        if repeat and update == 1:
            source = first_draws[item]
            require(source['window'] == w and source['item'] == item and source['image_id'] == identity
                    and source['task_ids'] == [t['task_id'] for t in candidates]
                    and source['draw_seed'] == address_seed(worker['seed'],CONJUNCTION_IMPORTANCE_STUDY,'proposal',w,0,item)
                    and 0. <= source['threshold'] < 1., 'literal same-window first-draw identity')
            selected = source['selected_index']
            require(type(selected) is int and 0 <= selected < len(candidates)
                    and source['selected_task_id'] == candidates[selected]['task_id']
                    and math.fsum(probabilities[:selected]) <= source['threshold']
                    < math.fsum(probabilities[:selected+1]), 'recorded uniform first choice reused exactly')
            draw_seed = threshold = None  # No second random draw or fresh conditional probability.
        else:
            draw_seed = address_seed(worker['seed'],CONJUNCTION_IMPORTANCE_STUDY,'proposal',w,update,item)
            threshold = random.Random(draw_seed).random(); cumulative = 0.; selected = len(candidates)-1
            for j, probability in enumerate(probabilities):
                cumulative += probability
                if threshold < cumulative:
                    selected = j; break
        menu = dict(item=item,image_id=identity,task_ids=[t['task_id'] for t in candidates],
                    candidate_prompts=prompts,completions=completions,token_logprobs=menu_lp,scores=scores,
                    softmax=softmax,probabilities=probabilities,uniform_probability=1./len(candidates),
                    selected_index=selected,selected_task_id=candidates[selected]['task_id'],
                    draw_seed=draw_seed,threshold=threshold)
        if repeat:
            menu.update(selection_mode='reuse_window_first_draw' if update else 'window_first_draw',
                        source_step_index=2*w,source_draw_seed=source['draw_seed'] if update else draw_seed,
                        source_threshold=source['threshold'] if update else threshold,
                        conditional_uniform_draw=update == 0,
                        probability_semantics='reused_first_draw_marginal_not_conditional' if update else 'fresh_uniform')
        menus.append(menu)
        emit('proposal',window=w,update=update,step_index=step_index,**menu)
    require(roles() == incoming, 'all incoming proposal scores preserve both roles and Adam')
    model.activate('solver'); model.model.zero_grad(set_to_none=True)
    accumulator = [model.torch.zeros_like(p) for _,p in model.named['solver']]
    raw_norms = []; corrected_norms = []; selected_answers = 0
    for menu in menus:
        guard(); item = menu['item']; identity = menu['image_id']; selected = menu['selected_index']
        weight = menu['uniform_probability']/menu['probabilities'][selected]
        require(0 < weight <= 4.+1e-14 and (not uniform_arm or weight == 1.), 'bounded exact importance weight')
        task = tasks[identity,menu['selected_task_id']]
        metadata = dict(stage='solver_question',item=item,image_id=identity,task_id=task['task_id'],action=selected)
        live('solver_question',window=w,update=update,step_index=step_index,item=item)
        with open_image(identity) as image:
            result = backward_answers(model,image,task,'set',0,1.,cfg['score_replay_tolerance'],guard)
        norm_squared = accumulate_importance_gradient(model,accumulator,.25*weight)
        corrected = weight*weight*norm_squared
        require(math.isfinite(corrected), 'finite corrected question second moment')
        menu.update(raw_gradient_norm_squared=norm_squared,corrected_norm_squared=corrected,
                    importance_weight=weight)
        raw_norms.append(norm_squared); corrected_norms.append(corrected)
        selected_answers += len(task['answers']); residual = max(residual,result['maximum_replay_residual'])
        for key,value in result['calls'].items(): expected[key] += value
        tokens['solver_sequence'] += result['sequence_tokens']; tokens['solver_backward'] += result['backward_tokens']
        emit('solver_example',window=w,update=update,step_index=step_index,item=item,image_id=identity,
             task_id=task['task_id'],action_index=selected,importance_weight=weight,batch_weight=.25,
             raw_gradient_norm_squared=norm_squared,corrected_norm_squared=corrected,
             gradient_parameter_tensors=len(model.named['solver']),gradient_norm_dtype='float64_of_fp32',**result)
    with model.torch.no_grad():
        for (_,parameter), total in zip(model.named['solver'], accumulator):
            require(parameter.grad is None and bool(model.torch.isfinite(total).all()), 'finite fresh batch accumulator')
            parameter.grad = total
    norm = model.step('solver'); expected['solver_optimizer'] += 1
    solver_step = dict(model.last_step); after_solver = roles()
    require(after_solver['proposer'] == incoming['proposer'], 'corrected solver step preserves P and its Adam')
    emit('solver_update',window=w,update=update,step_index=step_index,gradient_norm=norm,
         step=solver_step,roles_before=incoming,roles_after=after_solver,logical_steps=dict(model.steps),
         accumulator_semantics='mean_four_unclipped_importance_corrected_raw_question_gradients')
    del accumulator
    p_norm = p_step = None
    if learned and step_index > 0:
        model.activate('proposer'); model.model.zero_grad(set_to_none=True)
        for menu in menus:
            details = importance_actor_coefficients(menu['softmax'],menu['probabilities'],menu['selected_index'],
                                                    menu['raw_gradient_norm_squared'],scale_before)
            require(details['importance_weight'] == menu['importance_weight'], 'same detached S and P correction')
            emit('actor_coefficients',window=w,update=update,step_index=step_index,item=menu['item'],
                 image_id=menu['image_id'],scale_before=scale_before,batch_weight=.25,**details)
            for action,(prompt,targets,recorded,c) in enumerate(zip(menu['candidate_prompts'],menu['completions'],
                                                                  menu['token_logprobs'],details['coefficients'])):
                for verbalizer,sign,target,old_lp in zip(('YES','NO'),(1.,-1.),targets,recorded):
                    guard(); identity = menu['image_id']
                    metadata = dict(stage='actor_update',item=menu['item'],action=action,image_id=identity,
                                    task_id=menu['task_ids'][action],verbalizer=verbalizer)
                    live('actor_update',window=w,update=update,step_index=step_index,item=menu['item'],action=action)
                    with open_image(identity) as image:
                        lp = model.sequence_logps(image,prompt,target,role='proposer',grad=True)
                        values = lp.detach().cpu().double().tolist()
                        replay = max(abs(a-b) for a,b in zip(values,old_lp))
                        require(len(values) == len(old_lp) and replay <= cfg['score_replay_tolerance'],
                                'unchanged complete incoming policy score replay')
                        coefficient = .25*sign*c
                        loss = coefficient*lp.double().sum(); loss_value = float(loss.detach())
                        loss.backward(); del loss, lp; model.finish_backward()
                    residual = max(residual,replay); expected['sequence'] += 1; expected['backward'] += 1
                    tokens['proposer_sequence'] += 1; tokens['proposer_backward'] += 1
                    emit('proposer_score',window=w,update=update,step_index=step_index,**metadata,
                         coefficient=coefficient,token_ids=target,token_logprobs=values,
                         loss=loss_value,maximum_replay_residual=replay)
        p_norm = model.step('proposer'); p_step = dict(model.last_step); expected['proposer_optimizer'] += 1
    final_roles = roles()
    require(final_roles['solver'] == after_solver['solver']
            and (learned and step_index > 0 or final_roles['proposer'] == incoming['proposer']),
            'P phase preserves committed S; frozen or first-step P unchanged')
    raw_mean = math.fsum(raw_norms)/4.
    scale_after = max(cfg['importance_scale_floor'],raw_mean if scale_before is None else
                      cfg['importance_scale_decay']*scale_before+(1.-cfg['importance_scale_decay'])*raw_mean)
    require(math.isfinite(scale_after) and scale_after >= 1e-12, 'finite past-only raw-gradient EMA')
    require({k:model.calls[k]-start_calls[k] for k in expected} == expected, 'all actual importance calls accounted')
    model.signal_recorder = None
    result = dict(calls=expected,token_exposures=tokens,selected_answer_exposures=selected_answers,
                  scale_before=scale_before,scale_after=scale_after,mean_raw_norm_squared=raw_mean,
                  mean_corrected_norm_squared=math.fsum(corrected_norms)/4.,
                  solver_step=solver_step,proposer_step=p_step,proposer_gradient_norm=p_norm,
                  maximum_replay_residual=residual,incoming_roles=incoming,final_roles=final_roles,
                  final_full_states={r:state_hash(model.capture_role(r)) for r in model.named},
                  logical_steps=dict(model.steps),sequence_events=sequence_position,
                  actions=[dict(image_id=m['image_id'],task_id=m['selected_task_id'],selected_index=m['selected_index'])
                           for m in menus])
    if repeat:
        result['window_first_draws'] = first_draws if update else [dict(window=w,**{
            key:m[key] for key in ('item','image_id','task_ids','selected_index','selected_task_id','draw_seed','threshold')})
            for m in menus]
        result['conditional_uniform_gradient_claim'] = update == 0
    emit('step_complete',window=w,update=update,step_index=step_index,**result)
    return result


def run_importance(project, root, index):
    """A separately guarded execution profile of the shared positive-set learner."""
    from PIL import Image, ImageOps
    from .proposer_diagnostic import QuestionSignalModel
    project,root = Path(project),Path(root); started = time.monotonic()
    frozen = authenticate(project,root)
    require({'src/natural_train.py','src/verified_train.py','src/proposer_diagnostic.py','src/natural_sparse.py'}
            <= set(frozen['source']) and {'config.json','bank.json'} <= set(frozen['run']),
            'full shared implementation and immutable public bank/configuration')
    prepared = prepare_importance(root,index); cfg = prepared['cfg']; worker = prepared['worker']
    repeat = cfg['study'] == CONJUNCTION_REPEAT_STUDY
    admission = json.loads((root/'conjunction_admission.json').read_text())
    release = json.loads((root/'release.json').read_text())
    stem = 'natural-uniform-repeat-batch' if repeat else 'natural-importance'
    require(admission['schema'] == stem+'-learning-admission-v1'
            and release['schema'] == stem+'-training-release-v1'
            and admission['status'] == release['status'] == 'RELEASED'
            and admission['references_loaded'] is False and admission['previous_failed_gates_preserved'] is True,
            'independent prospective importance release')
    for value in (admission,release):
        require(value['study'] == cfg['study'] and value['config_sha256'] == sha(root/'config.json')
                and value['bank_sha256'] == sha(root/'bank.json') and value['freeze_sha256'] == sha(root/'freeze.json'),
                'exact current scientific release bindings')
    require(admission['source_bank_receipt_sha256'] == canonical_hash(prepared['receipt'])
            and release['conjunction_admission_sha256'] == sha(root/'conjunction_admission.json')
            and release['source_archive_sha256'] == sha(root/'source.tar.gz')
            and release['source_files'] == len(frozen['source']) and release['input_files'] == len(frozen['run']),
            'literal source closure and original bank admission')
    job = os.environ.get('SLURM_JOB_ID','')
    require(job.isascii() and job.isdigit() and int(job) > 0, 'literal allocated job before model loading')
    output = root/'outputs'/str(index); output.mkdir(parents=True,exist_ok=False)
    stream = (output/'records.jsonl').open('x',buffering=1); model = None
    binding = dict(schema=cfg['schema'],study=cfg['study'],worker=index,job_id=job,**worker,
                   config_sha256=sha(root/'config.json'),bank_sha256=sha(root/'bank.json'),
                   source_bank_sha256=cfg['source_bank_sha256'],feedback=cfg['feedback'],
                   solver_lr=cfg['solver_lr'],proposer_lr=cfg['proposer_lr'],
                   proposer_policy=cfg['proposer_policy'],initial_logical_steps=dict(solver=384,proposer=0),
                   training_admission_sha256=cfg['training_admission_sha256'],
                   checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'],
                   freeze_sha256=sha(root/'freeze.json'),qualification_admission_sha256=sha(root/'conjunction_admission.json'))
    if repeat:
        binding.update(schedule_replay=cfg['schedule_replay'],draw_namespace=CONJUNCTION_IMPORTANCE_STUDY,
                       uniform_repeat_batch=True,gradient_scale_is_diagnostic_only=True)
    def emit(kind, **fields):
        row = dict(binding,kind=kind,elapsed_seconds=time.monotonic()-started)
        require(all(row[k] == fields[k] for k in set(row)&set(fields)), 'consistent importance event identity')
        row.update(fields); stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        if kind == 'entry': save_json(output/'entry.json',row)
    def live(phase, **fields):
        value = dict(worker=index,job_id=job,phase=phase,elapsed_seconds=time.monotonic()-started,**fields)
        path = output/'live.tmp'; path.write_text(json.dumps(value,sort_keys=True,allow_nan=False)); path.replace(output/'live.json')
    def guard():
        require(time.monotonic()-started < cfg['runtime_limit_seconds'], 'finite importance worker wall guard')
    def open_image(identity):
        with Image.open(prepared['image_root']/prepared['images'][identity]['image_path']) as image:
            return ImageOps.exif_transpose(image).convert('RGB')
    try:
        guard(); live('loading')
        model = QuestionSignalModel(dict(cfg,initialization_seed=worker['seed']))
        restore_importance_parent(model,prepared['parent'])
        initial = {r:state_hash(model.capture_role(r,include_rng=False)) for r in model.named}
        initial_parameters = {r:state_hash(dict(model.named[r])) for r in model.named}
        emit('entry',qualification=False,parent=prepared['parent'],settings=prepared['settings'],
             initial_roles=initial,initial_full_states={r:state_hash(model.capture_role(r)) for r in model.named},
             initial_parameter_hashes=initial_parameters,initial_logical_steps=dict(model.steps),
             initial_adam_empty=False,initial_proposer_adam_empty=True,model=model.spec,
             training_admission_sha256=cfg['training_admission_sha256'],checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'],
             bank_receipt=prepared['receipt'],feedback=cfg['feedback'],importance_epsilon=.25,
             importance_scale_decay=.9,importance_scale_floor=1e-12,first_solver_step_initializes_scale=True,
             initial_scale=None,actor_optimizer_steps=127 if worker['proposer']=='learned' else 0,
             calls=dict(model.calls),benchmark_references_loaded=False,
             versions=dict(torch=model.torch.__version__),runtime_device_environment={k:os.environ.get(k) for k in
                 ('ROCR_VISIBLE_DEVICES','SLURM_PROCID','SLURM_LOCALID','SLURMD_NODENAME','SLURM_JOB_PARTITION')})
        expected = dict.fromkeys(model.calls,0)
        tokens = dict(generation=0,solver_sequence=0,solver_backward=0,proposer_sequence=0,proposer_backward=0)
        scale = None; maximum_residual = 0.; answer_exposures = 0; nonzero = dict(solver=0,proposer=0)
        for window in prepared['schedules']:
            window_started = time.monotonic(); first_draws = None
            for update in range(2):
                guard()
                result = collect_importance_step(model,prepared,window,update,scale,emit,live,guard,open_image,
                                                 first_draws=first_draws)
                if repeat and update == 0:
                    first_draws = result['window_first_draws']
                scale = result['scale_after']; answer_exposures += result['selected_answer_exposures']
                maximum_residual = max(maximum_residual,result['maximum_replay_residual'])
                for key,n in result['calls'].items(): expected[key] += n
                for key,n in result['token_exposures'].items(): tokens[key] += n
                nonzero['solver'] += int(result['solver_step']['parameters_changed'])
                nonzero['proposer'] += int(result['proposer_step'] is not None and result['proposer_step']['parameters_changed'])
                require(model.calls == expected, 'cumulative actual importance accounting')
            emit('window_complete',window=window['window'],window_seconds=time.monotonic()-window_started,
                 calls=dict(model.calls),logical_steps=dict(model.steps),scale=scale)
        expected_p = 127 if worker['proposer']=='learned' else 0
        policy_calls = 0 if worker['importance_arm']=='uniform' else 4*851
        actor_calls = (policy_calls-2*sum(len(c['task_ids']) for c in prepared['schedules'][0]['contexts'])
                       if worker['proposer']=='learned' else 0)
        require(model.steps == dict(solver=512,proposer=expected_p) and expected['solver_optimizer'] == 128
                and expected['proposer_optimizer'] == expected_p and expected['generation'] == 0,
                'complete 128 solver steps and first-step-excluded proposer horizon')
        require(expected == dict(generation=0,sequence=2*answer_exposures+policy_calls+actor_calls,
                                 backward=answer_exposures+actor_calls,solver_optimizer=128,proposer_optimizer=expected_p),
                'independent complete-population physical call formula')
        final_roles = {r:state_hash(model.capture_role(r,include_rng=False)) for r in model.named}
        final_parameters = {r:state_hash(dict(model.named[r])) for r in model.named}
        final_fields = dict(calls=dict(model.calls),logical_steps=dict(model.steps),initial_roles=initial,
            final_roles=final_roles,final_full_states={r:state_hash(model.capture_role(r)) for r in model.named},
            initial_parameter_hashes=initial_parameters,final_parameter_hashes=final_parameters,
            final_rng_sha256=state_hash(model.capture_role('solver')['rng']),token_exposures=tokens,
            selected_answer_exposures=answer_exposures,nonzero_updates=nonzero,final_scale=scale,
            maximum_replay_residual=maximum_residual,downstream_efficacy_established=False)
        require(worker['proposer']=='learned' or final_roles['proposer'] == initial['proposer'],
                'frozen role and empty Adam preserved for both controls')
        emit('finished',**final_fields); stream.close()
        checkpoint = dict(binding,qualification=False,model=model.spec,
                          roles={r:model.capture_role(r) for r in model.named},parent=prepared['parent'],**final_fields)
        model.torch.save(checkpoint,output/'checkpoint.pt')
        authenticate(project,root); guard()
        require(prepare_importance(root,index)['receipt'] == prepared['receipt'], 'complete public/parent bindings unchanged')
        guard()
        live('complete',logical_steps=dict(model.steps),calls=dict(model.calls))
        save_json(output/'complete.json',dict(binding,status='COMPLETE',implementation_pass=True,qualification=False,
            entry_sha256=sha(output/'entry.json'),records_sha256=sha(output/'records.jsonl'),
            checkpoint_sha256=sha(output/'checkpoint.pt'),live_sha256=sha(output/'live.json'),
            parent=prepared['parent'],settings=prepared['settings'],seconds=time.monotonic()-started,**final_fields))
    except BaseException as error:
        if not stream.closed: stream.close()
        save_json(output/'failure.json',dict(binding,error=type(error).__name__+': '+str(error),
            traceback=traceback.format_exc(),calls=None if model is None else dict(model.calls),seconds=time.monotonic()-started))
        raise


def importance_self_checks():
    """Independent CPU autograd/enumeration checks, with no data or model loading."""
    import torch
    from types import SimpleNamespace
    checks = 0; maximum_residual = 0.
    generator = torch.Generator().manual_seed(2026092199)
    for size in (2,3,4):
        for case in range(40):
            logits = (torch.randn(size,generator=generator,dtype=torch.float64)*
                      (20. if case == 0 else 2.)).requires_grad_()
            gradients = torch.randn(size,7,generator=generator,dtype=torch.float64)
            h = gradients.square().sum(1)
            if case == 1: h.zero_()
            p = logits.softmax(0); pi = .25/size+.75*p
            scale = .7
            objective = ((1./size)**2*h/pi).sum()/scale
            expected, = torch.autograd.grad(objective,logits)
            softmax, probabilities = importance_policy(logits.detach().tolist())
            actual = torch.zeros(size,dtype=torch.float64)
            expectation = torch.zeros(7,dtype=torch.float64)
            for selected in range(size):
                result = importance_actor_coefficients(softmax,probabilities,selected,float(h[selected]),scale)
                actual += probabilities[selected]*torch.tensor(result['coefficients'],dtype=torch.float64)
                expectation += probabilities[selected]*result['importance_weight']*gradients[selected]
                require(result['importance_weight'] <= 4., 'exploration bounds without clipped weights')
                checks += 1
            residual = float((actual-expected).abs().max())
            maximum_residual = max(maximum_residual,residual)
            require(residual < 1e-11 and torch.allclose(expectation,gradients.mean(0),atol=1e-13,rtol=0),
                    'enumerated actor derivative and unbiased raw solver gradient')
            checks += 2
    # Compare actual gradient accumulation to the derivative of a jointly formed
    # weighted loss, including cancellation across complete-question gradients.
    parameters = [torch.nn.Parameter(torch.tensor([.2,-.3],dtype=torch.float32)),
                  torch.nn.Parameter(torch.tensor([.4],dtype=torch.float32))]
    class Container:
        def parameters(self): return iter(parameters)
        def zero_grad(self,set_to_none=True):
            for p in parameters: p.grad = None
    model = SimpleNamespace(role='solver',graph_live=False,torch=torch,model=Container(),
                            named={'solver':list(zip(('a','b'),parameters))})
    contributions = [(.5,[1.,-2.,.3]),(.2,[-1.,2.,-.3]),(.1,[.4,.1,.8]),(.25,[-.2,.4,-.6])]
    accumulator = [torch.zeros_like(p) for p in parameters]; norms = []
    for coefficient, vector in contributions:
        loss = (parameters[0]*torch.tensor(vector[:2])).sum()+parameters[1][0]*vector[2]
        loss.backward(); norms.append(accumulate_importance_gradient(model,accumulator,coefficient))
    joint = sum(c*((parameters[0]*torch.tensor(v[:2])).sum()+parameters[1][0]*v[2]) for c,v in contributions)
    joint.backward()
    require(all(torch.allclose(total,p.grad,atol=1e-7,rtol=0) for total,p in zip(accumulator,parameters)),
            'complete-question buffer equals independently differentiated weighted batch')
    require(all(abs(n-math.fsum(float(torch.tensor(x,dtype=torch.float32))**2 for x in v)) < 1e-13
                for n,(_,v) in zip(norms,contributions)), 'FP64 norm of native FP32 question gradient')
    checks += 2
    negatives = 0
    for callback in (lambda:importance_policy([0.]),lambda:importance_policy([0.,float('nan')]),
                     lambda:importance_actor_coefficients([.5,.5],[.5,.5],0,-1.,1.),
                     lambda:importance_actor_coefficients([.5,.5],[.5,.5],0,1.,0.),
                     lambda:importance_actor_coefficients([.5,.5],[.4,.6],0,1.,1.)):
        try: callback()
        except RuntimeError: negatives += 1
        else: raise AssertionError('invalid importance input accepted')
    return dict(status='PASS',checks=checks,negative_checks=negatives,maximum_residual=maximum_residual,
                variable_menu_sizes=[2,3,4],no_model_calls=True,no_reference_reads=True)


def conjunction_workers():
    return [dict(objective='set', proposer=p, seed=s)
            for s in CONJUNCTION_SEEDS for p in PROPOSERS]


def scale_workers(checkpoint_hashes):
    return [dict(objective='set', proposer=proposer, seed=seed, source_worker=source,
                 source_checkpoint_sha256=checkpoint_hashes[source])
            for proposer, offset in (('learned', 0), ('frozen', 6))
            for i, seed in enumerate(CONJUNCTION_SEEDS) for source in (offset+i,)]


def scale_segment(cfg, start):
    """Fixed calendar/resource segments do not change scientific window addresses."""
    require(type(start) is int and cfg['initial_window'] <= start < 2500,
            'unfinished committed scale boundary')
    cursor = cfg['initial_window']; matches = []
    for segment in cfg['segment_plan']:
        end = min(cursor+cfg['max_segment_windows'],
                  min(s//2 for s in cfg['checkpoint_solver_steps'] if s//2 > cursor))
        require(set(segment) == {'start_window','stop_window','walltime_seconds'}
                and segment['start_window'] == cursor and segment['stop_window'] == end
                and type(segment['walltime_seconds']) is int
                and 3600 <= segment['walltime_seconds'] <= 172800,
                'complete finite scale segment plan with every fixed milestone')
        if cursor <= start < end: matches.append(segment)
        cursor = end
    require(cursor == 2500 and len(matches) == 1
            and cfg['runtime_limit_seconds'] == max(s['walltime_seconds'] for s in cfg['segment_plan'])-300,
            'exact final horizon and per-allocation guard')
    return dict(matches[0], resume_window=start, runtime_limit_seconds=matches[0]['walltime_seconds']-300)


def prepare_conjunction_scale(root, index, path_mappings=None):
    """Authenticate the original bank and admitted H joint/P0 histories; no labels."""
    import tarfile
    from .natural_sparse import validate_conjunction_learning_bank
    root = Path(root); cfg = json.loads((root/'config.json').read_text())
    require(conjunction_teacher_config(cfg) and cfg['study'] == CONJUNCTION_SCALE_STUDY,
            'separately named paired-progress scale study')
    validate_workers(cfg)
    require(type(index) is int and index in cfg['executed_indices'], 'released scale worker')
    mappings = dict(path_mappings or {})
    def local(value):
        path = Path(value)
        require(path.is_absolute() and all(Path(a).is_absolute() and Path(b).is_absolute()
                for a,b in mappings.items()), 'absolute explicit scale dependency paths')
        matches = [(Path(a),Path(b)) for a,b in mappings.items() if path == Path(a) or Path(a) in path.parents]
        require(len(matches) <= 1, 'unambiguous dependency mapping')
        return matches[0][1]/path.relative_to(matches[0][0]) if matches else path
    source = local(cfg['source_training_root'])
    def pinned(name, key):
        require(sha(source/name) == cfg[key], 'literal admitted H dependency '+name)
        return json.loads((source/name).read_text())
    old = pinned('config.json','source_config_sha256')
    admission = pinned('training_admission.json','training_admission_sha256')
    caps = pinned('checkpoint_admission.json','checkpoint_admission_sha256')
    freeze = pinned('freeze.json','source_freeze_sha256')
    closure = pinned('evaluation/source_hold_close.json','source_closure_sha256')
    require(closure['status'] == 'CLOSED' and closure['all_source_and_input_pins_unchanged'] is True
            and closure['all_owned_jobs_complete_off_queue'] is True,
            'closed historical study; previous failed scientific decision remains unchanged')
    require(old['study'] == CONJUNCTION_HORIZON_STUDY
            and old['window_offset'] == old['additional_windows'] == 64
            and old['schedule_replay'] == 'repeat_original_64_same_order',
            'H is the literal second64-window prefix of the same base-start method')
    for value in (admission,caps):
        require(value['status'] == 'PASS' and value['implementation_pass'] is True
                and value['references_loaded'] is False and value['complete_new_workers'] == 9
                and value['config_sha256'] == cfg['source_config_sha256']
                and value['freeze_sha256'] == cfg['source_freeze_sha256']
                and value['bank_sha256'] == cfg['bank_sha256'], 'complete native H population')
    require(admission['checkpoint_admission_sha256'] == cfg['checkpoint_admission_sha256'],
            'H event and tensor admissions agree')
    for key in ('model','solver_lr','proposer_lr','proposer_policy','feedback','answer_target_ending',
                'max_solver_tokens','max_pixels','score_replay_tolerance','bank_sha256','source_bank_sha256',
                'source_native_audit_sha256','source_data_root'):
        require(cfg[key] == old[key], 'unchanged original scientific setting '+key)
    with tarfile.open(source/'source.tar.gz','r:gz') as archive:
        members = archive.getmembers()
        require(len(members) == len(freeze['source']) and {m.name for m in members} == set(freeze['source'])
                and all(m.isfile() for m in members), 'historical source archive population')
        for member in members:
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest() == freeze['source'][member.name],
                    'historical source authenticated against its own freeze')
    bank = json.loads((root/'bank.json').read_text()); image_root = local(cfg['source_data_root'])
    images,tasks,schedules,settings,bank_receipt = validate_conjunction_learning_bank(
        root,bank,dict(old,study=CONJUNCTION_TEACHER_STUDY,source_data_root=str(image_root)))
    bank_receipt = dict(bank_receipt,source_data_root=cfg['source_data_root'])
    worker = cfg['phase_workers']['pilot'][index]; source_worker = worker['source_worker']
    row = {r['worker']:r for r in admission['new_workers']}[source_worker]
    cap = {r['worker']:r for r in caps['new_workers']}[source_worker]
    output = source/'outputs'/str(source_worker)
    for name,suffix in (('records','jsonl'),('complete','json'),('checkpoint','pt')):
        require(sha(output/(name+'.'+suffix)) == row[name+'_sha256'] == cap[name+'_sha256'],
                'exact complete H endpoint '+name)
    complete = json.loads((output/'complete.json').read_text())
    steps = dict(solver=256,proposer=128 if worker['proposer']=='learned' else 0)
    require(complete['status'] == 'COMPLETE' and complete['implementation_pass'] is True
            and complete['study'] == CONJUNCTION_HORIZON_STUDY
            and complete['worker'] == source_worker and complete['seed'] == worker['seed']
            and complete['proposer'] == worker['proposer']
            and complete['continuation_arm'] == ('joint_continue' if worker['proposer']=='learned' else 'frozen_control_continue')
            and complete['logical_steps'] == steps
            and complete['checkpoint_sha256'] == worker['source_checkpoint_sha256'],
            'learned A or never-trained frozen C complete original prefix')
    for key in ('config_sha256','freeze_sha256','bank_sha256','job_id','seed','proposer'):
        require(complete[key] == row[key] == cap[key], 'H endpoint identity '+key)
    binding = dict(source_worker=source_worker,source_checkpoint_sha256=worker['source_checkpoint_sha256'],
        source_complete_sha256=row['complete_sha256'],source_records_sha256=row['records_sha256'],
        source_config_sha256=cfg['source_config_sha256'],source_freeze_sha256=cfg['source_freeze_sha256'],
        source_archive_sha256=sha(source/'source.tar.gz'),source_closure_sha256=cfg['source_closure_sha256'],
        training_admission_sha256=cfg['training_admission_sha256'],checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'],
        initial_logical_steps=steps,source_calls=complete['cumulative_calls'],source_cumulative_calls=complete['cumulative_calls'],
        total_committed_solver_steps=5000,initial_window=128,schedule_replay=cfg['schedule_replay'],
        historical_prefix_reused=True)
    receipt = dict(bank_receipt,scale_study=cfg['study'],initial_window=128,total_windows=2500)
    scale_segment(cfg,128)
    return dict(cfg=cfg,worker=worker,images=images,tasks=tasks,schedules=schedules,
        settings=dict(settings,runtime_limit_seconds=cfg['runtime_limit_seconds']),receipt=receipt,
        image_root=image_root,parent=dict(path=str(output/'checkpoint.pt'),complete=complete,cap=cap,binding=binding))


def scale_file_prefix(path, length):
    require(type(length) is int and length > 0, 'positive committed record prefix length')
    h = hashlib.sha256(); remaining = length
    with Path(path).open('rb') as stream:
        while remaining:
            chunk = stream.read(min(remaining,1024*1024))
            require(bool(chunk), 'complete committed record prefix')
            h.update(chunk); remaining -= len(chunk)
        stream.seek(length-1); require(stream.read(1) == b'\n', 'commit ends at complete JSON line')
    return h.hexdigest()


def validate_scale_checkpoint(payload, cfg, worker, config_sha256, freeze_sha256):
    """Pure metadata/tensor-hash checks, usable by independent CPU admission."""
    require(payload['schema'] == CONJUNCTION_TEACHER_SCHEMA
            and payload['checkpoint_schema'] == 'natural-conjunction-scale-checkpoint-v1'
            and payload['study'] == CONJUNCTION_SCALE_STUDY and payload['qualification'] is False
            and payload['config_sha256'] == config_sha256 and payload['freeze_sha256'] == freeze_sha256
            and payload['bank_sha256'] == cfg['bank_sha256'] and payload['model'] == cfg['model']
            and payload['worker'] == worker and payload['checkpoint_boundary'] == 'after_commit_and_proposer_step'
            and payload['parent']['source_checkpoint_sha256'] == worker['source_checkpoint_sha256'],
            'exact scale resume study/worker/source/input/committed boundary')
    next_window = payload['next_window']; learned = worker['proposer'] == 'learned'
    require(type(next_window) is int and 128 < next_window <= 2500
            and set(payload['roles']) == {'solver','proposer'}, 'complete resumable role population')
    expected_steps = dict(solver=2*next_window,proposer=next_window if learned else 0)
    require({r:v['step'] for r,v in payload['roles'].items()} == expected_steps,
            'no half-window or extra committed updates')
    rng = {state_hash(v['rng']) for v in payload['roles'].values()}
    require(len(rng) == 1, 'both roles share one committed RNG boundary')
    for role,value in payload['roles'].items():
        require(value['role'] == role and state_hash(value) == payload['full_states'][role]
                and state_hash({k:v for k,v in value.items() if k != 'rng'}) == payload['role_states'][role],
                'exact complete parameters/Adam/RNG hashes')
    calls = payload['progress']['expected_calls']
    windows = next_window-payload['scale_start_window']
    require(windows > 0 and calls == payload['calls'] and calls['solver_optimizer'] == 4*windows
            and calls['proposer_optimizer'] == (windows if learned else 0)
            and calls['generation'] == 0, 'physical shadow updates distinct from committed updates')
    require(len(payload['progress']['window_times']) == windows
            and len(payload['progress']['differences']) == windows
            and len(payload['progress']['utilities']) == 2*windows
            and len(payload['progress']['menu_sizes']) == 4*windows,
            'all accepted windows retain their summaries')
    require(payload['cumulative_calls'] == {k:payload['parent']['source_calls'][k]+v for k,v in calls.items()},
            'accepted cumulative calls include literal incoming history')
    if not learned:
        require(payload['role_states']['proposer'] == payload['progress']['initial']['proposer'],
                'original frozen proposer and empty Adam remain exact')
    return dict(next_window=next_window,logical_steps=expected_steps,rng_sha256=next(iter(rng)),
                full_states=payload['full_states'],calls=calls)


def restore_scale_parent(model, prepared):
    parent = prepared['parent']; binding = parent['binding']; complete = parent['complete']; cap = parent['cap']
    require(sha(parent['path']) == binding['source_checkpoint_sha256'], 'H checkpoint before deserialization')
    payload = model.torch.load(parent['path'],map_location='cpu',weights_only=False)
    require(payload['study'] == CONJUNCTION_HORIZON_STUDY and payload['qualification'] is False
            and payload['model'] == model.spec and payload['calls'] == complete['calls']
            and set(payload['roles']) == {'solver','proposer'}, 'literal complete H native payload')
    for key in ('config_sha256','bank_sha256','freeze_sha256','job_id'):
        require(payload[key] == complete[key], 'H payload identity '+key)
    require(len({state_hash(v['rng']) for v in payload['roles'].values()}) == 1, 'shared H RNG')
    for role,value in payload['roles'].items():
        require(value['role'] == role and value['step'] == binding['initial_logical_steps'][role]
                and state_hash(value['parameters']) == complete['final_parameter_hashes'][role]
                and state_hash({k:v for k,v in value.items() if k != 'rng'}) == complete['final_roles'][role]
                == cap['roles'][role]['role_state_sha256'], 'admitted H role and full Adam')
        model.restore_role(value)
    require(all(state_hash(model.capture_role(r)) == state_hash(payload['roles'][r]) for r in model.named)
            and all(v == 0 for v in model.calls.values()), 'exact prefix restoration before new physical calls')
    return dict(binding)


def deficit_workers(checkpoint_hashes):
    return [dict(objective='set', proposer='learned' if arm == 'learned_deficit' else 'frozen',
                 seed=seed, deficit_arm=arm, source_worker=source,
                 source_checkpoint_sha256=checkpoint_hashes[source])
            for arm in ('learned_deficit','frozen_proposer','direct_hardest')
            for source,seed in enumerate(CONJUNCTION_SEEDS)]


def policy_deployment_workers(solver_hashes, proposer_hashes):
    return [dict(objective='set',proposer='frozen',seed=seed,deployment_arm='frozen_p0',
                 source_worker=i,source_checkpoint_sha256=solver_hashes[i],
                 proposer_source_worker=2*i,proposer_checkpoint_sha256=proposer_hashes[2*i])
            for i,seed in enumerate(CONJUNCTION_SEEDS)]


def prepare_deficit_curriculum(root, index, path_mappings=None, check_images=True):
    """Actual CPU input/parent admission, without constructing a model or reading outcomes."""
    from .proposer_diagnostic import prepare_image_choice
    from .natural_eval import image_for
    root=Path(root); cfg=json.loads((root/'config.json').read_text()); mappings=dict(path_mappings or {})
    require(conjunction_teacher_config(cfg) and cfg['study']==CONJUNCTION_DEFICIT_STUDY,
            'separate direct deficit preparation')
    validate_workers(cfg)
    require(type(index) is int and index in cfg['executed_indices'], 'released direct deficit worker')
    def local(value):
        path=Path(value); matches=[(Path(k),Path(v)) for k,v in mappings.items()
                                  if path==Path(k) or Path(k) in path.parents]
        require(path.is_absolute() and len(matches)<=1 and
                all(Path(k).is_absolute() and Path(v).is_absolute() for k,v in mappings.items()),
                'explicit unambiguous external root mappings')
        return matches[0][1]/path.relative_to(matches[0][0]) if matches else path
    source=local(cfg['source_image_choice_root'])
    names={'config':'config.json','tasks':'assay_tasks.json','admission':'admission.json',
           'audit':'independent_arithmetic_audit.json','closure':'source_hold_closure.json'}
    documents={}
    for key,name in names.items():
        require(sha(source/name)==cfg['image_choice_'+key+'_sha256'], 'literal closed image-choice '+key)
        documents[key]=json.loads((source/name).read_text())
    admission,audit,closure=map(documents.__getitem__,('admission','audit','closure'))
    require(admission['status']==audit['status']=='PASS' and closure['status']=='CLOSED_UNCHANGED'
            and closure['independent_audit_sha256']==cfg['image_choice_audit_sha256']
            and audit['literal_receipts']['admission.json']==cfg['image_choice_admission_sha256']
            and audit['literal_receipts']['config.json']==cfg['image_choice_config_sha256']
            and closure['freeze_sha256']==sha(source/'freeze.json')
            and closure['release_sha256']==sha(source/'release.json'),
            'closed complete historical execution; failed scientific gates are not changed')
    old=documents['config']; worker=cfg['phase_workers']['pilot'][index]
    require(sha(local(cfg['source_data_root'])/'source_evidence/native_audit.json')==cfg['source_native_audit_sha256'],
            'literal full collection native audit')
    for key in ('source_training_root','training_admission_sha256','checkpoint_admission_sha256',
                'source_data_root','bank_sha256','source_bank_sha256',
                'model','solver_lr','proposer_lr','answer_target_ending','max_solver_tokens','max_pixels',
                'score_replay_tolerance'):
        require(cfg[key]==old[key], 'unchanged admitted parent/source/model: '+key)
    # Reuse the qualified historical public-population and H128 parent verifier.
    # It never opens historical outcomes; this mode discards all feedback/background addresses.
    historical=prepare_image_choice(source,worker['source_worker']*32,mappings,False)
    require(sha(root/'bank.json')==cfg['bank_sha256'] and
            historical['parent']['checkpoint_sha256']==worker['source_checkpoint_sha256'],
            'literal complete bank and selected H128 joint parent')
    bank=json.loads((root/'bank.json').read_text()); document=historical['document']
    targets=[t for grid in document['grids'] for t in grid['targets']]
    require(len(targets)==64 and len({t['image_id'] for t in targets})==64
            and all(len(t['task_ids'])==len(set(t['task_ids']))==4 for t in targets),
            'all sixty-four target photos and complete four-question menus')
    all_images={r['image_id']:r for r in bank['images']}
    images={t['image_id']:all_images[t['image_id']] for t in targets}
    tasks={(i,t['task_id']):t for i,r in images.items() for t in r['tasks']}
    for target in targets:
        require(images[target['image_id']]['split']=='train' and
                all((target['image_id'],t) in tasks for t in target['task_ids']), 'public train-only menus')
        conjunction_candidates([tasks[target['image_id'],t] for t in target['task_ids']])
    image_root=local(cfg['source_data_root'])
    if check_images:
        for row in images.values():
            image,_=image_for({'natural_image_root':str(image_root)},dict(row,dataset='natural_evidence'))
            image.close()
    schedules=[dict(window=16*round_index+g['grid_index'],round=round_index,grid_index=g['grid_index'],
                    contexts=[dict(t,family='conjunction') for t in g['targets']],probes=[])
               for round_index in range(4) for g in document['grids']]
    settings=dict(windows=64,updates_per_window=2,batch_size=4,probe_size=0,runtime_limit_seconds=12500)
    receipt=dict(schema='natural-deficit-curriculum-bank-admission-v1',status='PASS',
        bank_sha256=cfg['bank_sha256'],image_choice_tasks_sha256=cfg['image_choice_tasks_sha256'],
        image_choice_admission_sha256=cfg['image_choice_admission_sha256'],
        image_choice_audit_sha256=cfg['image_choice_audit_sha256'],
        image_choice_closure_sha256=cfg['image_choice_closure_sha256'],
        source_data_root=str(image_root.resolve()),selected_images=64,selected_questions=256,
        schedules_sha256=canonical_hash(schedules),image_manifest_sha256=canonical_hash(images),
        images_checked=64 if check_images else 0,references_loaded=False,
        historical_outcomes_loaded=False,feedback_images_used=0,background_images_used=0)
    return dict(cfg=cfg,images=images,tasks=tasks,schedules=schedules,settings=settings,receipt=receipt,
                document=document,parent=historical['parent'],image_root=image_root,worker=worker)


def prepare_policy_deployment(root, index, path_mappings=None, check_images=True):
    """Authenticate the closed curriculum and two literal role sources, without a model."""
    root=Path(root);cfg=json.loads((root/'config.json').read_text());mappings=dict(path_mappings or {})
    require(conjunction_teacher_config(cfg) and cfg['study']==CONJUNCTION_DEPLOYMENT_STUDY,
            'separate frozen policy deployment preparation')
    validate_workers(cfg);require(type(index) is int and index in (0,1,2),'one of three deployment seeds')
    def local(value):
        path=Path(value);matches=[(Path(a),Path(b)) for a,b in mappings.items() if path==Path(a) or Path(a) in path.parents]
        require(path.is_absolute() and len(matches)<=1,'literal unambiguous role-source mapping')
        return matches[0][1]/path.relative_to(matches[0][0]) if matches else path
    def pinned(directory,name,expected):
        require(sha(directory/name)==expected,'literal deployment dependency: '+name)
        return json.loads((directory/name).read_text())
    source=local(cfg['source_frozen_training_root'])
    old=pinned(source,'config.json',cfg['frozen_config_sha256'])
    admitted=pinned(source,'training_admission.json',cfg['frozen_training_admission_sha256'])
    caps=pinned(source,'checkpoint_admission.json',cfg['frozen_checkpoint_admission_sha256'])
    closed=pinned(source,'source_hold_closure.json',cfg['frozen_closure_sha256'])
    require(admitted['status']==caps['status']=='PASS' and admitted['complete_new_workers']==9
            and admitted['checkpoint_admission_sha256']==cfg['frozen_checkpoint_admission_sha256']
            and closed['status']=='CLOSED_UNCHANGED'
            and closed['freeze_sha256']==admitted['freeze_sha256']==sha(source/'freeze.json')
            and admitted['config_sha256']==caps['config_sha256']==cfg['frozen_config_sha256'],
            'complete immutable frozen comparators, without changing the prior failed decision')
    for key in ('source_training_root','training_admission_sha256','checkpoint_admission_sha256',
                'source_data_root','bank_sha256','source_bank_sha256','model','solver_lr','proposer_lr',
                'answer_target_ending','max_solver_tokens','max_pixels','score_replay_tolerance',
                'source_native_audit_sha256','source_image_choice_root','image_choice_config_sha256',
                'image_choice_tasks_sha256','image_choice_admission_sha256','image_choice_audit_sha256','image_choice_closure_sha256'):
        require(cfg[key]==old[key],'unchanged deployment curriculum/model: '+key)
    historical=prepare_deficit_curriculum(source,index+3,mappings,check_images)
    require(sha(root/'bank.json')==cfg['bank_sha256'],'literal unchanged deployment bank')
    worker=cfg['phase_workers']['pilot'][index];parent=historical['parent']
    require(worker['source_checkpoint_sha256']==parent['checkpoint_sha256'],'exact H128 solver parent')
    original=local(cfg['source_p0_training_root'])
    training=pinned(original,'training_admission.json',cfg['p0_training_admission_sha256'])
    checkpoints=pinned(original,'checkpoint_admission.json',cfg['p0_checkpoint_admission_sha256'])
    require(cfg['p0_training_admission_sha256']==CONJUNCTION_ORIGINAL_ADMISSION_SHA
            and cfg['p0_checkpoint_admission_sha256']=='990c1779e5323371898dff162d6fbeb296826b96de1c9ab62576183687402c0e'
            and training['status']==checkpoints['status']=='PASS','literal original initial-policy admissions')
    frozen=pinned(original,'freeze.json',training['freeze_sha256'])
    original_cfg=pinned(original,'config.json',training['config_sha256'])
    require(original_cfg['model']==cfg['model'],'same original model identity')
    import tarfile
    with tarfile.open(original/'source.tar.gz','r:gz') as archive:
        members=archive.getmembers()
        require(len(members)==len(frozen['source']) and {m.name for m in members}==set(frozen['source'])
                and all(m.isfile() for m in members),'complete original historical source archive')
        for member in members:
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest()==frozen['source'][member.name],
                    'authenticate original archived source against its own freeze')
    source_worker=worker['proposer_source_worker'];tr=training['new_workers'][source_worker]
    cap=checkpoints['new_workers'][source_worker];paired=checkpoints['new_workers'][source_worker+1]
    require(tr['worker']==cap['worker']==source_worker and tr['seed']==cap['seed']==worker['seed']
            and tr['proposer']=='frozen' and cap['roles']['proposer']['committed_step']==0
            and cap['roles']['proposer']['optimizer_states']==0
            and cap['initial_parameter_hashes']['proposer']==cap['final_parameter_hashes']['proposer']
                ==paired['initial_parameter_hashes']['proposer'], 'same-seed original P0, empty Adam, paired initialization')
    original_out=original/'outputs'/str(source_worker)
    for name in ('checkpoint','complete','records'):
        suffix='.pt' if name=='checkpoint' else '.jsonl' if name=='records' else '.json'
        require(tr[name+'_sha256']==cap[name+'_sha256']==sha(original_out/(name+suffix)), 'original proposer source '+name)
    require(worker['proposer_checkpoint_sha256']==cap['checkpoint_sha256'],'literal proposer checkpoint descriptor')
    proposer_parent=dict(source_worker=source_worker,seed=worker['seed'],checkpoint_path=str(original_out/'checkpoint.pt'),
        checkpoint_sha256=cap['checkpoint_sha256'],complete_sha256=cap['complete_sha256'],records_sha256=cap['records_sha256'],
        config_sha256=cap['config_sha256'],freeze_sha256=cap['freeze_sha256'],bank_sha256=cap['bank_sha256'],
        job_id=cap['job_id'],role_hash=cap['roles']['proposer']['role_state_sha256'],
        parameter_hash=cap['roles']['proposer']['parameter_sha256'],logical_step=0,optimizer_states=0,
        source_archive_sha256=sha(original/'source.tar.gz'),training_admission_sha256=cfg['p0_training_admission_sha256'],
        checkpoint_admission_sha256=cfg['p0_checkpoint_admission_sha256'])
    comparators=[]
    for i in range(3):
        row=admitted['new_workers'][i+3];caprow=caps['new_workers'][i+3]
        require(row['worker']==i+3 and row['deficit_arm']=='frozen_proposer'
                and row['seed']==CONJUNCTION_SEEDS[i] and row['records_sha256']==caprow['records_sha256']
                and row['source_checkpoint_sha256']==cfg['phase_workers']['pilot'][i]['source_checkpoint_sha256'],
                'all three same-parent frozen references')
        comparators.append(dict(worker=i,reference_worker=i+3,seed=row['seed'],
            records_path=str(source/'outputs'/str(i+3)/'records.jsonl'),records_sha256=row['records_sha256'],
            complete_sha256=row['complete_sha256'],source_checkpoint_sha256=row['source_checkpoint_sha256'],
            proposer_checkpoint_sha256=cfg['phase_workers']['pilot'][i]['proposer_checkpoint_sha256']))
    reference=comparators[index]
    require(sha(reference['records_path'])==reference['records_sha256'],'native equivalence reference bytes')
    require(sha(source/'outputs'/str(index+3)/'complete.json')==reference['complete_sha256'],'native equivalence complete capsule')
    settings=dict(historical['settings'],runtime_limit_seconds=5300)
    receipt=dict(historical['receipt'],schema='natural-policy-deployment-bank-admission-v1',
        frozen_config_sha256=cfg['frozen_config_sha256'],frozen_training_admission_sha256=cfg['frozen_training_admission_sha256'],
        frozen_checkpoint_admission_sha256=cfg['frozen_checkpoint_admission_sha256'],frozen_closure_sha256=cfg['frozen_closure_sha256'],
        p0_training_admission_sha256=cfg['p0_training_admission_sha256'],p0_checkpoint_admission_sha256=cfg['p0_checkpoint_admission_sha256'],
        execution_profile=cfg['execution_profile'],qualification_windows=17,qualification_barrier_seconds=300)
    return dict(historical,cfg=cfg,worker=worker,settings=settings,receipt=receipt,
                proposer_parent=proposer_parent,comparators=comparators,reference=reference)


def restore_policy_deployment_roles(model, prepared, solver_snapshot):
    """Original P0 without its RNG, then the exact H solver and authoritative shared RNG."""
    parent=prepared['proposer_parent']
    require(sha(parent['checkpoint_path'])==parent['checkpoint_sha256'],'literal P0 bytes before deserialize')
    payload=model.torch.load(parent['checkpoint_path'],map_location='cpu',weights_only=False)
    require(payload['model']==model.spec and payload['qualification'] is False,'original proposer model identity')
    for key in ('config_sha256','freeze_sha256','bank_sha256','job_id'):
        require(payload[key]==parent[key],'original P0 payload '+key)
    value={k:v for k,v in payload['roles']['proposer'].items() if k!='rng'}
    require(value['role']=='proposer' and value['step']==0 and not value['optimizer']['state']
            and state_hash(value)==parent['role_hash'] and state_hash(value['parameters'])==parent['parameter_hash'],
            'complete original P0 role; no solver or historical RNG transplant')
    model.restore_role(value);model.restore_role(solver_snapshot)
    require(model.steps==dict(solver=256,proposer=0)
            and state_hash(model.capture_role('solver'))==state_hash(solver_snapshot)
            and state_hash(model.capture_role('proposer',include_rng=False))==parent['role_hash']
            and state_hash(model.capture_role('proposer')['rng'])==prepared['parent']['rng_sha256'],
            'composite initial roles and exact H shared RNG')
    return {role:model.capture_role(role) for role in ('solver','proposer')}


def qualify_policy_deployment(model, prepared, root, index, job, emit, live, guard, open_image):
    """Fixed native17 prefix against frozen P128, then a bounded three-worker integrity barrier."""
    root=Path(root);reference=prepared['reference'];cfg=prepared['cfg']
    require(sha(reference['records_path'])==reference['records_sha256'],'literal comparator prefix source')
    keys={
        'window_start':('round','grid_index','contexts','incoming_roles','incoming_full_states','logical_steps'),
        'proposal':('image_id','item','task_ids','candidate_prompts','completions','token_logprobs','scores','probabilities','selected_index','draw_seed','threshold'),
        'solver_example':None,
        'solver_update':('update','gradient_norm','step','roles_before','roles_after','logical_steps'),
        'window_complete':('actions','incoming_roles','final_roles','final_full_states','logical_steps','selected_answer_exposures')}
    expected=[]
    with Path(reference['records_path']).open() as handle:
        for line in handle:
            row=json.loads(line)
            if type(row.get('window')) is not int or row['window']>=17:continue
            if row['kind'] in keys or (row['kind']=='sequence' and row.get('stage') in ('incoming_policy','solver_update')):
                expected.append(row)
    require(expected and len([r for r in expected if r['kind']=='window_complete'])==17,'exact admitted prefix population')
    cursor=0;compared=0;tokens=dict(generation=0,solver_sequence=0,solver_backward=0,proposer_sequence=0,proposer_backward=0)
    initial={r:state_hash(model.capture_role(r)) for r in model.named}
    emit('qualification_entry',segment='native_equivalence',reference=reference,initial_full_states=initial,
         logical_steps=dict(model.steps),calls=dict(model.calls),windows=17)
    def replay(kind,**row):
        nonlocal cursor,compared
        require(cursor<len(expected),'native prefix contains no added selected events')
        old=expected[cursor];cursor+=1
        require(old['kind']==kind and old['window']==row['window'],'native equivalence event order')
        fields=keys.get(kind)
        if fields is None:
            ignored={'kind','worker','arm','seed','objective','proposer','elapsed_seconds','deficit_arm','sequence_position'}
            fields=tuple(k for k in old if k not in ignored)
        require(all(k in row and row[k]==old[k] for k in fields),'exact native P128 '+kind+' values/states')
        compared+=len(fields);emit(kind,segment='native_equivalence',**row)
    for window in prepared['schedules'][:17]:
        guard();result=collect_deficit_window(model,prepared,window,replay,
            lambda phase,**fields:live(phase,segment='native_equivalence',**fields),guard,open_image)
        for k,n in result['token_exposures'].items():tokens[k]+=n
        replay('window_complete',window=window['window'],calls=dict(model.calls),expected_calls=dict(model.calls),
               cumulative_token_exposures=dict(tokens),**{k:v for k,v in result.items() if k!='calls'})
    require(cursor==len(expected) and model.steps==dict(solver=290,proposer=128),'all17 native windows exactly matched')
    qualification=dict(schema='natural-policy-deployment-native-equivalence-v1',status='PASS',worker=index,
        seed=CONJUNCTION_SEEDS[index],job_id=job,config_sha256=sha(root/'config.json'),freeze_sha256=sha(root/'freeze.json'),
        scientific_protocol_sha256=cfg['scientific_protocol_sha256'],execution_profile=cfg['execution_profile'],
        reference=reference,windows=17,compared_events=cursor,compared_fields=compared,calls=dict(model.calls),
        token_exposures=tokens,initial_full_states=initial,final_full_states={r:state_hash(model.capture_role(r)) for r in model.named},
        logical_steps=dict(model.steps),references_loaded=False,scientific_windows_started=0)
    emit('qualification_complete',segment='native_equivalence',**qualification)
    destination=root/'outputs'/str(index)/'qualification.json'
    require(not destination.exists(),'qualification published once')
    temporary=destination.with_suffix('.tmp');save_json(temporary,qualification);temporary.replace(destination)
    pins=policy_deployment_barrier(root,cfg,job,qualification,prepared['comparators'],emit,live,guard)
    return qualification,pins


def policy_deployment_barrier(root,cfg,job,qualification,comparators,emit,live,guard):
    """Read only atomic integrity receipts; no worker's scientific outcomes enter this barrier."""
    root=Path(root)
    began=time.monotonic();pins={}
    while True:
        guard();require(time.monotonic()-began<cfg['qualification_barrier_seconds'],'bounded all-worker qualification barrier')
        require(not any((root/'outputs'/str(i)/'failure.json').exists() for i in range(3)),
                'any worker failure prevents scientific initialization')
        paths=[root/'outputs'/str(i)/'qualification.json' for i in range(3)]
        for i,path in enumerate(paths):
            if not path.exists():continue
            value=json.loads(path.read_text())
            require(value['status']=='PASS' and value['worker']==i and value['seed']==CONJUNCTION_SEEDS[i]
                    and value['job_id']==job and value['config_sha256']==qualification['config_sha256']
                    and value['freeze_sha256']==qualification['freeze_sha256']
                    and value['scientific_protocol_sha256']==qualification['scientific_protocol_sha256']
                    and value['execution_profile']==cfg['execution_profile'] and value['windows']==17
                    and value['reference']==comparators[i]
                    and value['logical_steps']==dict(solver=290,proposer=128)
                    and value['scientific_windows_started']==0 and value['references_loaded'] is False,
                    'every prefix has identical released ownership, sources and execution contract')
            pins[str(i)]=sha(path)
        if len(pins)==3:break
        live('qualification_barrier',segment='native_equivalence',completed_workers=sorted(pins));time.sleep(1)
    emit('qualification_barrier_pass',segment='native_equivalence',qualification_sha256=pins,job_id=job)
    return pins


def deficit_coefficients(scores, deficits):
    require(len(scores)==len(deficits)==4 and all(math.isfinite(x) for x in scores)
            and all(math.isfinite(d) and 0<=d<=1 for d in deficits), 'complete finite deficit menu')
    z=logsumexp(scores); probabilities=[math.exp(s-z) for s in scores]
    mean=math.fsum(p*d for p,d in zip(probabilities,deficits))
    coefficients=[-.25*p*(d-mean) for p,d in zip(probabilities,deficits)]
    require(abs(math.fsum(coefficients))<=1e-14, 'conditional softmax gradient sums to zero')
    return probabilities,mean,coefficients


def collect_deficit_window(model, prepared, window, emit, live, guard, open_image):
    """One guarded mode of the shared training loop; same loss, optimizer and role operations."""
    cfg=prepared['cfg']; worker=prepared['worker']; tasks=prepared['tasks']; images=prepared['images']
    w=window['window']; seed=worker['seed']; learned=worker['proposer']=='learned'
    deployment=cfg['study']==CONJUNCTION_DEPLOYMENT_STUDY
    reference_screen=cfg['study']=='natural-crossfit-learnability-screen-20260922-001'
    require(not reference_screen or not learned, 'reference fits never update the proposer')
    require(not deployment or (not learned and cfg['execution_profile']=='fast_frozen_no_cache_v1'),
            'no-cache profile is frozen-only')
    expected=dict.fromkeys(model.calls,0)
    tokens=dict(generation=0,solver_sequence=0,solver_backward=0,proposer_sequence=0,proposer_backward=0)
    start_calls=dict(model.calls); maximum_residual=0.; actions=[]; menus=[]; selected_answers=0
    nonzero_s=nonzero_p=0; metadata={}; sequence_position=0
    def states():return {r:state_hash(model.capture_role(r,include_rng=False)) for r in model.named}
    def full_states():return {r:state_hash(model.capture_role(r)) for r in model.named}
    def record_sequence(row):
        nonlocal sequence_position
        image=images[metadata['image_id']]
        emit('sequence',window=w,sequence_position=sequence_position,**metadata,
             image_sha256=image['image_sha256'],image_rgb_sha256=image['image_rgb_sha256'],**row)
        sequence_position+=1
    model.signal_recorder=record_sequence
    incoming=states(); full_incoming=full_states()
    emit('window_start',window=w,round=window['round'],grid_index=window['grid_index'],
         contexts=window['contexts'],incoming_roles=incoming,incoming_full_states=full_incoming,
         logical_steps=dict(model.steps),calls=dict(model.calls))
    for item,context in enumerate(window['contexts']):
        identity=context['image_id']; candidates=conjunction_candidates([tasks[identity,t] for t in context['task_ids']])
        if reference_screen:
            selected=context['reference_action']
            require(type(selected) is int and 0<=selected<4, 'fixed canonical reference action')
            action=dict(image_id=identity,task_id=candidates[selected]['task_id'],selected_index=selected)
            actions.append(action);selected_answers+=len(candidates[selected]['answers'])
            emit('reference_selection',window=w,item=item,selection='canonical_question_sweep',**action)
            continue
        deficits=[]
        for action,task in enumerate(candidates if not deployment else []):
            guard(); live('candidate_score',window=w,item=item,action=action)
            metadata=dict(stage='candidate_score',item=item,action=action,image_id=identity,task_id=task['task_id'])
            with open_image(identity) as image: score=conjunction_set_score(model,image,task,cfg['score_replay_tolerance'],guard)
            deficit=-math.expm1(min(0.,score['score'])); deficits.append(deficit)
            expected['sequence']+=score['sequence_count'];tokens['solver_sequence']+=score['sequence_tokens']
            emit('candidate_score',window=w,item=item,action=action,image_id=identity,task_id=task['task_id'],deficit=deficit,**score)
        metadata=dict(stage='incoming_policy',item=item,image_id=identity)
        with open_image(identity) as image:
            prompts,completions,menu_lp,scores=semantic_candidate_scores(model,image,candidates,guard,conjunction_candidate_prompt)
        if deployment:
            z=logsumexp(scores); probabilities=[math.exp(s-z) for s in scores]
        else:
            probabilities,mean,coefficients=deficit_coefficients(scores,deficits)
        expected['sequence']+=8;tokens['proposer_sequence']+=8
        draw_seed=address_seed(seed,'natural-deficit-curriculum-v1','proposal',w,item)
        threshold=random.Random(draw_seed).random();selected=3;cumulative=0.
        for j,p in enumerate(probabilities):
            cumulative+=p
            if threshold<cumulative:selected=j;break
        if worker.get('deficit_arm')=='direct_hardest':selected=max(range(4),key=lambda j:deficits[j])
        menu=dict(item=item,image_id=identity,task_ids=[t['task_id'] for t in candidates],candidate_prompts=prompts,
                  completions=completions,token_logprobs=menu_lp,scores=scores,probabilities=probabilities,
                  selected_index=selected,
                  draw_seed=draw_seed,threshold=threshold)
        if not deployment:menu.update(deficits=deficits,expected_deficit=mean,coefficients=coefficients)
        menus.append(menu);actions.append(dict(image_id=identity,task_id=candidates[selected]['task_id'],selected_index=selected))
        selected_answers+=len(candidates[selected]['answers']); emit('proposal',window=w,**menu)
    require(states()==incoming and full_states()==full_incoming, 'all incoming measurements preserve both roles, Adam and RNG')
    for update in range(2):
        model.activate('solver');model.model.zero_grad(set_to_none=True)
        before=states()
        for item,action in enumerate(actions):
            guard();live('solver_update',window=w,update=update,item=item)
            metadata=dict(stage='solver_update',update=update,item=item,**action)
            with open_image(action['image_id']) as image:
                result=backward_answers(model,image,tasks[action['image_id'],action['task_id']],
                    'set',0,.25,cfg['score_replay_tolerance'],guard)
            maximum_residual=max(maximum_residual,result['maximum_replay_residual'])
            for key,n in result['calls'].items():expected[key]+=n
            tokens['solver_sequence']+=result['sequence_tokens'];tokens['solver_backward']+=result['backward_tokens']
            emit('solver_example',window=w,update=update,item=item,image_id=action['image_id'],
                 task_id=action['task_id'],action_index=action['selected_index'],**result)
        norm=model.step('solver');expected['solver_optimizer']+=1
        nonzero_s+=int(norm>0 and model.last_step['parameters_changed'])
        require(states()['proposer']==incoming['proposer'], 'solver phase preserves inherited proposer and Adam')
        emit('solver_update',window=w,update=update,gradient_norm=norm,step=dict(model.last_step),
             roles_before=before,roles_after=states(),logical_steps=dict(model.steps))
    committed=states()['solver']
    if deployment or reference_screen:
        require(states()['proposer']==incoming['proposer'], 'frozen deployed proposer and Adam unchanged')
        require({k:model.calls[k]-start_calls[k] for k in expected}==expected,
                'only actual incoming policy and solver calls; no diagnostic or cached forwards')
        model.signal_recorder=None
        return dict(calls=expected,token_exposures=tokens,nonzero_solver=nonzero_s,nonzero_proposer=0,
            selected_answer_exposures=selected_answers,maximum_replay_residual=maximum_residual,
            actions=actions,post_policy=[],proposer_gradient_norm=None,proposer_step=None,
            incoming_roles=incoming,final_roles=states(),final_full_states=full_states(),
            logical_steps=dict(model.steps),sequence_events=sequence_position)
    model.activate('proposer');model.model.zero_grad(set_to_none=True)
    for menu in menus:
        for action,(prompt,targets,recorded,c) in enumerate(zip(menu['candidate_prompts'],menu['completions'],menu['token_logprobs'],menu['coefficients'])):
            for verbalizer,sign,target,old_lp in zip(('YES','NO'),(1.,-1.),targets,recorded):
                guard();metadata=dict(stage='teacher_update',item=menu['item'],action=action,
                    image_id=menu['image_id'],task_id=menu['task_ids'][action],verbalizer=verbalizer)
                with open_image(menu['image_id']) as image:
                    lp=model.sequence_logps(image,prompt,target,role='proposer',grad=True)
                    values=lp.detach().cpu().double().tolist()
                    residual=max(abs(a-b) for a,b in zip(values,old_lp))
                    require(len(values)==len(old_lp) and residual<=cfg['score_replay_tolerance'],'unchanged incoming proposer replay')
                    coefficient=sign*c if learned else 0.;loss=coefficient*lp.double().sum();loss_value=float(loss.detach())
                    loss.backward();del loss,lp;model.finish_backward()
                maximum_residual=max(maximum_residual,residual);expected['sequence']+=1;expected['backward']+=1
                tokens['proposer_sequence']+=len(target);tokens['proposer_backward']+=len(target)
                emit('proposer_score',window=w,**metadata,coefficient=coefficient,hypothetical_coefficient=sign*c,
                     token_ids=target,token_logprobs=values,loss=loss_value,maximum_replay_residual=residual)
    p_norm=p_step=None
    if learned:
        p_norm=model.step('proposer');p_step=dict(model.last_step);expected['proposer_optimizer']+=1
        nonzero_p=int(p_norm>0 and p_step['parameters_changed'])
    else:
        model.model.zero_grad(set_to_none=True)
        require(states()['proposer']==incoming['proposer'], 'frozen proposer parameters and nonempty Adam unchanged')
    require(states()['solver']==committed, 'teacher update preserves committed solver and Adam')
    after_update=full_states();post=[]
    for menu in menus:
        metadata=dict(stage='post_policy',item=menu['item'],image_id=menu['image_id'])
        candidates=[tasks[menu['image_id'],t] for t in menu['task_ids']]
        with open_image(menu['image_id']) as image:
            prompts,targets,lps,scores=semantic_candidate_scores(model,image,candidates,guard,conjunction_candidate_prompt)
        probabilities,mean,_=deficit_coefficients(scores,menu['deficits']);expected['sequence']+=8;tokens['proposer_sequence']+=8
        row=dict(item=menu['item'],image_id=menu['image_id'],task_ids=menu['task_ids'],scores=scores,token_logprobs=lps,
            probabilities=probabilities,expected_deficit_before=menu['expected_deficit'],expected_deficit_after=mean,
            expected_deficit_change=mean-menu['expected_deficit'],
            entropy_before=-math.fsum(p*math.log(p) for p in menu['probabilities'] if p),
            entropy_after=-math.fsum(p*math.log(p) for p in probabilities if p),
            total_variation=.5*math.fsum(abs(p-q) for p,q in zip(probabilities,menu['probabilities'])),
            selected_deficit=menu['deficits'][menu['selected_index']])
        post.append(row);emit('post_policy',window=w,**row)
    require(full_states()==after_update,'post-update measurement preserves both roles and RNG')
    require({k:model.calls[k]-start_calls[k] for k in expected}==expected,'complete independent deficit-window call accounting')
    model.signal_recorder=None
    return dict(calls=expected,token_exposures=tokens,nonzero_solver=nonzero_s,nonzero_proposer=nonzero_p,
        selected_answer_exposures=selected_answers,maximum_replay_residual=maximum_residual,
        actions=actions,post_policy=post,proposer_gradient_norm=p_norm,proposer_step=p_step,
        incoming_roles=incoming,final_roles=states(),final_full_states=full_states(),
        logical_steps=dict(model.steps),sequence_events=sequence_position)


def conjunction_horizon_workers(checkpoint_hashes):
    """Nine new continuations; A/B share the literal learned parent checkpoint."""
    return [dict(objective='set', proposer='learned' if arm == 'joint_continue' else 'frozen',
                 seed=seed, continuation_arm=arm, source_worker=source,
                 source_checkpoint_sha256=checkpoint_hashes[source])
            for arm in ('joint_continue','freeze_learned_proposer','frozen_control_continue')
            for offset,seed in enumerate(CONJUNCTION_SEEDS)
            for source in [2*offset + (0 if arm == 'frozen_control_continue' else 1)]]


def conjunction_continuation_source(cfg, index):
    """Authenticate the old admitted bytes and old archived sources, never current code."""
    import tarfile
    require(cfg['study'] == CONJUNCTION_HORIZON_STUDY, 'continuation-only parent binding')
    root = Path(cfg['original_training_root'])
    require(root.is_absolute(), 'literal original training root')
    documents = {}
    for name in ('training_admission','checkpoint_admission'):
        path = root/(name+'.json')
        require(sha(path) == cfg['original_'+name+'_sha256'], 'literal admitted original endpoint population')
        value = json.loads(path.read_text()); documents[name] = value
        require(value['status'] == 'PASS' and value['implementation_pass'] is True
                and value['references_loaded'] is False and value['complete_new_workers'] == 6,
                'complete previously admitted original six fits')
    admission = documents['training_admission']; checkpoints = documents['checkpoint_admission']
    require(admission['checkpoint_admission_sha256'] == cfg['original_checkpoint_admission_sha256'],
            'original event and checkpoint admissions coupled')
    original_cfg = json.loads((root/'config.json').read_text())
    freeze = json.loads((root/'freeze.json').read_text())
    require(original_cfg['study'] == CONJUNCTION_TEACHER_STUDY
            and sha(root/'config.json') == admission['config_sha256']
            and sha(root/'freeze.json') == admission['freeze_sha256']
            and sha(root/'bank.json') == admission['bank_sha256'] == cfg['bank_sha256'],
            'unchanged original recipe, bank and historical source freeze')
    for key in ('model','solver_lr','proposer_lr','proposer_policy','feedback','answer_target_ending',
                'max_solver_tokens','max_pixels','score_replay_tolerance','source_bank_sha256','source_native_audit_sha256'):
        require(original_cfg[key] == cfg[key], 'unchanged continuation scientific setting: '+key)
    with tarfile.open(root/'source.tar.gz','r:gz') as archive:
        members = archive.getmembers()
        require(len(members) == len(freeze['source']) and {m.name for m in members} == set(freeze['source'])
                and all(m.isfile() for m in members), 'literal complete historical source archive')
        for member in members:
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest() == freeze['source'][member.name],
                    'historical source member matches its own freeze')
    worker = cfg['phase_workers']['pilot'][index]; source = worker['source_worker']
    rows = {r['worker']:r for r in admission['new_workers']}
    caps = {r['worker']:r for r in checkpoints['new_workers']}
    row, cap = rows[source], caps[source]
    require(row['seed'] == cap['seed'] == worker['seed']
            and row['proposer'] == ('frozen' if worker['continuation_arm'] == 'frozen_control_continue' else 'learned')
            and row['objective'] == cap['objective'] == 'set', 'exact parent seed and training condition')
    output = root/'outputs'/str(source)
    for name,suffix in (('records','jsonl'),('complete','json'),('checkpoint','pt')):
        require(sha(output/(name+'.'+suffix)) == row[name+'_sha256'] == cap[name+'_sha256'],
                'literal admitted parent '+name)
    complete = json.loads((output/'complete.json').read_text())
    require(complete['status'] == 'COMPLETE' and complete['implementation_pass'] is True
            and complete['study'] == CONJUNCTION_TEACHER_STUDY
            and complete['seed'] == worker['seed'] and complete['worker'] == source
            and complete['logical_steps'] == dict(solver=128,proposer=0 if source%2 == 0 else 64)
            and row['checkpoint_sha256'] == worker['source_checkpoint_sha256'],
            'exact original complete checkpoint and logical boundary')
    for key in ('config_sha256','bank_sha256','freeze_sha256','job_id'):
        require(complete[key] == row[key] == cap[key], 'parent native identity '+key)
    binding = dict(continuation_arm=worker['continuation_arm'],source_worker=source,
        source_checkpoint_sha256=row['checkpoint_sha256'],source_complete_sha256=row['complete_sha256'],
        source_records_sha256=row['records_sha256'],source_config_sha256=row['config_sha256'],
        source_freeze_sha256=row['freeze_sha256'],source_archive_sha256=sha(root/'source.tar.gz'),
        original_training_admission_sha256=cfg['original_training_admission_sha256'],
        original_checkpoint_admission_sha256=cfg['original_checkpoint_admission_sha256'],
        window_offset=64,additional_windows=64,schedule_replay=cfg['schedule_replay'],
        initial_logical_steps=complete['logical_steps'],source_calls=complete['calls'],
        new_continuation_fits=True,original_endpoints_reused_as_initial_states=True,
        new_matched_frozen_controls=False)
    return output/'checkpoint.pt', complete, cap, binding


def restore_conjunction_continuation(model, source):
    path, complete, cap, binding = source
    payload = model.torch.load(path,map_location='cpu',weights_only=False)
    require(payload['qualification'] is False and payload['model'] == model.spec
            and payload['study'] == CONJUNCTION_TEACHER_STUDY
            and payload['calls'] == binding['source_calls'] and set(payload['roles']) == {'solver','proposer'},
            'native original checkpoint model, history and both roles')
    for key in ('config_sha256','bank_sha256','freeze_sha256','job_id'):
        require(payload[key] == complete[key], 'parent checkpoint identity '+key)
    rng_hashes = {state_hash(value['rng']) for value in payload['roles'].values()}
    require(len(rng_hashes) == 1, 'one shared saved RNG boundary across both roles')
    for role in ('solver','proposer'):
        value = payload['roles'][role]
        require(value['role'] == role and value['step'] == binding['initial_logical_steps'][role]
                and state_hash(value['parameters']) == complete['final_parameter_hashes'][role]
                and state_hash({k:v for k,v in value.items() if k != 'rng'}) == complete['final_roles'][role]
                == cap['roles'][role]['role_state_sha256'], 'admitted role parameters, Adam and logical step')
        model.restore_role(value)
    require(model.steps == binding['initial_logical_steps'] and all(n == 0 for n in model.calls.values())
            and all(state_hash(model.capture_role(role)) == state_hash(payload['roles'][role])
                    for role in ('solver','proposer')), 'exact two-role/RNG restore with fresh physical counters')
    return dict(binding,restored_rng_sha256=next(iter(rng_hashes)))


def conjunction_question_json(task):
    require(isinstance(task['question'], str) and task['question'], 'complete natural question')
    return json.dumps(task['question'], ensure_ascii=False, separators=(',', ':'))


def conjunction_candidates(tasks):
    require(2 <= len(tasks) <= 4, 'nontrivial bounded natural-question menu')
    keyed = [(conjunction_question_json(t).encode('utf-8'), t) for t in tasks]
    require(len({key for key, _ in keyed}) == len(keyed), 'unique question-text action identities')
    return [task for _, task in sorted(keyed, key=lambda pair:pair[0])]


def conjunction_candidate_prompt(task):
    return ('Assess whether practicing this question would help a visual solver learn '
            'to answer image-grounded category questions. Answer only YES or NO.'
            '\nQuestion:\n' + conjunction_question_json(task))


def conjunction_probe_roster(root, bank, cfg):
    """Authenticate a literal public-only probe overlay; never edit the source bank."""
    require(conjunction_teacher_config(cfg) and cfg['study'] == CONJUNCTION_COVERAGE_STUDY,
            'separate prospectively selected feedback population')
    path = Path(root)/'probe_roster.json'
    require(path.is_file() and not path.is_symlink() and sha(path) == cfg['probe_roster_sha256'],
            'literal frozen probe roster')
    document = json.loads(path.read_text())
    require(set(document) == {'schema','study','profile','source_bank_sha256','probes','references_loaded'}
            and document['schema'] == 'natural-conjunction-probe-roster-v1'
            and document['study'] == cfg['study'] and document['profile'] == cfg['probe_profile']
            and document['source_bank_sha256'] == cfg['source_bank_sha256'] == CONJUNCTION_ORIGINAL_BANK_SHA
            and document['references_loaded'] is False, 'target-free probe address document and original full bank')
    probes = document['probes']
    require(isinstance(probes,list) and len(probes) == 64
            and all(isinstance(p,dict) and set(p) == {'image_id','task_id'}
                    and isinstance(p['image_id'],str) and isinstance(p['task_id'],str) for p in probes)
            and probes == sorted(probes,key=lambda p:(p['image_id'],p['task_id']))
            and len({p['image_id'] for p in probes}) == 64, 'canonical sixty-four distinct probe photographs')
    images = {row['image_id']:row for row in bank['images']}
    def members(addresses):
        result = []
        for p in addresses:
            require(p['image_id'] in images and images[p['image_id']]['split'] == 'probe',
                    'only original public probe-split photos enter feedback')
            candidates = [t for t in images[p['image_id']]['tasks'] if t['task_id'] == p['task_id']]
            require(len(candidates) == 1, 'one complete compiler-supported probe task')
            result.append(candidates[0])
        return result
    original = bank['schedules'][0]['probes']
    old_tasks, selected_tasks = members(original), members(probes)
    direction = lambda t:(t['query']['horizontal_relation'],t['query']['vertical_relation'])
    original_ids = {p['image_id'] for p in original}
    old_addresses = {(p['image_id'],p['task_id']) for p in original}
    categories = {a for t in selected_tasks for a in t['answers']}
    require(Counter(map(direction,selected_tasks)) == Counter(map(direction,old_tasks))
            and Counter(len(t['answers']) for t in selected_tasks) == Counter({1:59,2:4,3:1})
            and Counter(len(t['answers']) for t in old_tasks) == Counter({1:59,2:4,3:1})
            and len({(p['image_id'],p['task_id']) for p in probes} & old_addresses) == 32
            and len({p['image_id'] for p in probes} - original_ids) == 23
            and {a for t in old_tasks for a in t['answers']} <= categories
            and len(categories) == (67 if cfg['probe_profile'] == 'coverage67' else 40),
            'fixed direction/cardinality/change-count controls and declared public category coverage')
    return probes, dict(probe_profile=cfg['probe_profile'],probe_roster_sha256=sha(path),
        original_probe_addresses_sha256=canonical_hash(original),probe_addresses_sha256=canonical_hash(probes),
        answer_categories=len(categories),probe_answer_sequences=70,changed_questions=32,new_probe_images=23,
        complete_supported_answer_sets_retained=True,references_loaded=False)


def conjunction_probe_overlay(root, bank, cfg, validated):
    """Keep the admitted train schedule; bind all replacement probe pixels and tasks."""
    from PIL import Image, ImageOps
    from copy import deepcopy
    images,tasks,schedules,settings,source_receipt = validated
    probes, binding = conjunction_probe_roster(root,bank,cfg)
    train_ids = {c['image_id'] for w in schedules for c in w['contexts']}
    probe_ids = {p['image_id'] for p in probes}
    require(len(train_ids) == 256 and not train_ids & probe_ids, 'unchanged disjoint training population')
    images = {i:r for i,r in images.items() if i in train_ids}
    tasks = {key:t for key,t in tasks.items() if key[0] in train_ids}
    source = Path(cfg['source_data_root']).resolve()
    for row in bank['images']:
        if row['image_id'] not in probe_ids:
            continue
        path = source/row['image_path']
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(source)
                and sha(path) == row['image_sha256'], 'actual frozen replacement-probe image bytes')
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
            try:
                require(list(image.size) == row['image_size']
                        and hashlib.sha256(image.tobytes()).hexdigest() == row['image_rgb_sha256'],
                        'actual canonical replacement-probe pixels')
            finally:
                image.close()
        images[row['image_id']] = deepcopy(row)
        for task in row['tasks']:
            tasks[row['image_id'],task['task_id']] = deepcopy(task)
    effective = [dict(contexts=deepcopy(w['contexts']),probes=deepcopy(probes)) for w in schedules]
    require(len(images) == 320 and [w['contexts'] for w in effective] ==
            [w['contexts'] for w in bank['schedules']], 'only feedback roster changes')
    receipt = dict(schema='natural-conjunction-probe-roster-validation-v1',status='PASS',
        source_bank_receipt=source_receipt,source_data_root=str(source),learning_images=320,
        schedules_digest=canonical_hash(effective),train_contexts_sha256=canonical_hash([w['contexts'] for w in effective]),
        selected_image_bytes_and_RGB_verified=True,full_answer_sets_retained=True,**binding)
    return images,tasks,effective,settings,receipt


def conjunction_bank(root, bank, cfg):
    from .natural_sparse import validate_conjunction_learning_bank
    require(conjunction_teacher_config(cfg) and cfg['max_solver_tokens'] == 64,
            'separate positive natural-answer study')
    require(cfg['bank_sha256'] == sha(root/'bank.json'), 'literal conjunction bank')
    coverage = cfg['study'] == CONJUNCTION_COVERAGE_STUDY
    # Authenticate the original compiler/bank with its original contract. The
    # separate overlay below changes no source facts, complete answers or menus.
    base_cfg = (dict(cfg,study=CONJUNCTION_TEACHER_STUDY)
                if coverage or cfg['study'] == CONJUNCTION_HORIZON_STUDY else cfg)
    validated = validate_conjunction_learning_bank(root,bank,base_cfg)
    if coverage:
        validated = conjunction_probe_overlay(root,bank,cfg,validated)
    images,tasks,schedules,settings,receipt = validated
    require({k:settings[k] for k in ('windows','updates_per_window','batch_size','probe_size')} ==
            dict(windows=64,updates_per_window=2,batch_size=4,probe_size=64)
            and type(settings['runtime_limit_seconds']) is int
            and 0 < settings['runtime_limit_seconds'] == cfg['runtime_limit_seconds'] <= 18000,
            'fixed conjunction exposure and prospectively bounded wall limit')
    require(receipt['status'] == 'PASS' and receipt['references_loaded'] is False,
            'complete public conjunction input admission')
    require(len(schedules) == 64 and all(len(w['contexts']) == 4 and len(w['probes']) == 64
            and w['probes'] == schedules[0]['probes'] for w in schedules),
            'all fixed contexts and all immutable question probes')
    contexts = [c for w in schedules for c in w['contexts']]
    require(len({c['image_id'] for c in contexts}) == 256
            and len({p['image_id'] for p in schedules[0]['probes']}) == 64,
            'expanded distinct-photo populations, never recycling old small schedules')
    for key, task in tasks.items():
        require(key == (task['image_id'],task['task_id']) and key[0] in images
                and task['family'] == 'conjunction'
                and task['answers'] and len(task['answers']) == len(set(task['answers']))
                and all(a in bank['vocabulary'] for a in task['answers']),
                'unique complete supported-category events')
    for c in contexts:
        require(images[c['image_id']]['split'] == 'train' and c['family'] == 'conjunction'
                and 2 <= len(c['task_ids']) <= 4 and len(set(c['task_ids'])) == len(c['task_ids'])
                and all((c['image_id'],t) in tasks for t in c['task_ids']), 'new train-only finite menu')
    for p in schedules[0]['probes']:
        require(images[p['image_id']]['split'] == 'probe' and (p['image_id'],p['task_id']) in tasks,
                'image-disjoint public feedback questions')
    return images,tasks,schedules,settings,receipt


def conjunction_admission(root, cfg, receipt):
    path = root/'conjunction_admission.json'; value = json.loads(path.read_text())
    scale = cfg['study'] == CONJUNCTION_SCALE_STUDY
    coverage = cfg['study'] == CONJUNCTION_COVERAGE_STUDY
    horizon = cfg['study'] == CONJUNCTION_HORIZON_STUDY
    deficit = cfg['study'] == CONJUNCTION_DEFICIT_STUDY
    deployment = cfg['study'] == CONJUNCTION_DEPLOYMENT_STUDY
    require(value['schema'] == ('natural-conjunction-scale-learning-admission-v1' if scale else
                               'natural-policy-deployment-admission-v1' if deployment else
                               'natural-deficit-curriculum-admission-v1' if deficit else
                               'natural-conjunction-horizon-learning-admission-v1' if horizon else
                               'natural-conjunction-probe-coverage-learning-admission-v1' if coverage
                               else 'natural-conjunction-learning-admission-v1')
            and value['status'] == 'RELEASED' and value['study'] == cfg['study']
            and value['new_matched_frozen_controls'] is (not (coverage or horizon)) and value['references_loaded'] is False
            and value['previous_failed_gates_preserved'] is True, 'separate conjunction learning release')
    require(value['config_sha256'] == sha(root/'config.json')
            and value['freeze_sha256'] == sha(root/'freeze.json')
            and value['bank_sha256'] == cfg['bank_sha256'] == sha(root/'bank.json')
            and value['source_bank_receipt_sha256'] == canonical_hash(receipt),
            'bound conjunction configuration, complete bank and validator receipt')
    for name in ('input_audit_sha256','scientific_protocol_sha256'):
        require(isinstance(value[name],str) and len(value[name]) == 64
                and set(value[name]) <= set('0123456789abcdef'), 'prospective input/protocol pins')
    release = json.loads((root/'release.json').read_text())
    freeze = json.loads((root/'freeze.json').read_text())
    require(release['schema'] == ('natural-conjunction-scale-training-release-v1' if scale else
                                 'natural-policy-deployment-training-release-v1' if deployment else
                                 'natural-deficit-curriculum-training-release-v1' if deficit else
                                 'natural-conjunction-horizon-training-release-v1' if horizon else
                                 'natural-conjunction-probe-coverage-training-release-v1' if coverage
                                 else 'natural-conjunction-training-release-v1')
            and release['status'] == 'RELEASED'
            and release['conjunction_admission_sha256'] == sha(path)
            and release['config_sha256'] == sha(root/'config.json')
            and release['freeze_sha256'] == sha(root/'freeze.json')
            and release['bank_sha256'] == sha(root/'bank.json')
            and release['source_archive_sha256'] == sha(root/'source.tar.gz')
            and release['source_files'] == len(freeze['source'])
            and release['input_files'] == len(freeze['run']),
            'literal post-freeze learning release without circular hash dependencies')
    if scale:
        for document in (value,release):
            require(all(document[k] == cfg[k] for k in ('training_admission_sha256','checkpoint_admission_sha256',
                'source_config_sha256','source_freeze_sha256','source_closure_sha256','initial_window',
                'total_committed_solver_steps','checkpoint_every_windows','checkpoint_solver_steps','segment_plan','schedule_replay')),
                'explicit fixed scale protocol, inherited histories and finite segments')
    if coverage:
        require(freeze['run'].get('probe_roster.json') == cfg['probe_roster_sha256']
                == sha(root/'probe_roster.json'), 'probe overlay belongs to the current source/input freeze')
        for document in (value,release):
            require(document['reused_original_frozen_controls'] is True
                    and document['original_training_admission_sha256'] == CONJUNCTION_ORIGINAL_ADMISSION_SHA
                    and document['probe_profile'] == cfg['probe_profile']
                    and document['probe_roster_sha256'] == cfg['probe_roster_sha256'],
                    'reused frozen fits retain original provenance; never labelled newly executed')
    if horizon:
        for document in (value,release):
            require(document['new_continuation_fits'] is True
                    and document['original_endpoints_reused_as_initial_states'] is True
                    and all(document[key] == cfg[key] for key in ('original_training_admission_sha256',
                        'original_checkpoint_admission_sha256','window_offset','additional_windows','schedule_replay')),
                    'literal admitted continuation boundaries, not newly initialized controls')
    if deficit:
        for document in (value,release):
            require(document['new_continuation_fits'] is True
                    and document['original_endpoints_reused_as_initial_states'] is True
                    and all(document[key]==cfg[key] for key in ('training_admission_sha256',
                        'checkpoint_admission_sha256','image_choice_tasks_sha256','schedule_replay')),
                    'separate deficit learning release binds admitted starts and all target photos')
    if deployment:
        for document in (value,release):
            require(document['mixed_role_initialization'] is True and document['new_continuation_fits'] is False
                    and document['reused_frozen_comparators'] is True
                    and all(document[key]==cfg[key] for key in ('execution_profile','qualification_windows',
                        'qualification_barrier_seconds','frozen_training_admission_sha256','frozen_checkpoint_admission_sha256',
                        'p0_training_admission_sha256','p0_checkpoint_admission_sha256','image_choice_tasks_sha256','schedule_replay')),
                    'literal role transplant and mandatory native qualification; no relabelled continuation')
    return sha(path)


def conjunction_set_score(model, image, task, tolerance, guard):
    """The same complete-answer event as backward_answers, with no decoding."""
    answers = task['answers']
    require(answers and len(set(answers)) == len(answers), 'unique nonempty supported category set')
    prompt = solver_prompt(task['question'])
    targets = [model.target_ids(answer) for answer in answers]
    require(model.target_eos_id == 248046 and all(t and t[-1] == 248046 for t in targets)
            and len({tuple(t) for t in targets}) == len(targets),
            'distinct complete canonical category events including native chat end')
    rows = []
    for answer, target in zip(answers,targets):
        guard(); values = _score(model,image,prompt,target,'solver')
        require(len(values) == len(target) and len(values) >= 2, 'complete content and boundary token scores')
        rows.append(dict(answer=answer,target_token_ids=target,token_logprobs=values,
            content_logp=math.fsum(values[:-1]),chat_end_logp=values[-1],summed_logp=math.fsum(values)))
    mass = logsumexp([r['summed_logp'] for r in rows])
    content = logsumexp([r['content_logp'] for r in rows])
    require(math.isfinite(mass) and mass <= tolerance, 'finite supported complete-event log probability')
    return dict(question=task['question'],answers=list(answers),completions=rows,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),score=mass,
        content_logmass=content,chat_end_adjustment=mass-content,
        boundary_interpretation='complete_logmass_minus_content_prefix_logmass; not mean EOS logp',
        sequence_count=len(rows),sequence_tokens=sum(map(len,targets)))


def conjunction_log_progress(before, after):
    require(len(before) == len(after) == 64 and all(type(x) in (int,float) and math.isfinite(x)
            for x in before+after), 'all sixty-four finite immutable question scores')
    gains = [a-b for b,a in zip(before,after)]
    return dict(utility=math.fsum(gains)/64,denominator=64,
        before=math.fsum(before)/64,after=math.fsum(after)/64,
        question_increases=sum(x>0 for x in gains),question_decreases=sum(x<0 for x in gains),
        interpretation='Mean complete supported-category set-event logmass progress; conditional detector premise, not truth accuracy.')


def packet_workers():
    return [dict(objective='set', proposer=p, seed=s)
            for s in PACKET_SEEDS for p in ('frozen', 'learned')]


PACKET_FAMILIES = ('category_pair', 'left_of_pair', 'above_pair')


def semantic_family_workers():
    return packet_workers()  # Historical logical slots retained; only 0/2 execute.


def build_semantic_family_schedule(bank, source_cfg, source_admission, source_rows):
    """Project admitted training choices to branch counts; never inspect utilities."""
    require(source_cfg['study'] == SEMANTIC_TEACHER_STUDY and semantic_teacher_config(source_cfg)
            and source_admission['status'] == 'PASS' and source_admission['implementation_pass'] is True
            and source_admission['complete_new_workers'] == 4
            and source_admission['references_loaded'] is False, 'complete original semantic training')
    tasks = {(r['image_id'], p['packet_id']): p for r in bank['images'] for p in r['packets']}
    result = []
    for worker, seed in zip((1, 3), PACKET_SEEDS):
        rows = source_rows[worker]
        require(rows[0]['kind'] == 'entry' and rows[-1]['kind'] == 'finished'
                and all(r['worker'] == worker and r['seed'] == seed and r['proposer'] == 'learned' for r in rows),
                'literal complete learned trajectory')
        starts = [r for r in rows if r['kind'] == 'window_start']
        ends = [r for r in rows if r['kind'] == 'window_complete']
        proposals = [r for r in rows if r['kind'] == 'proposal']
        require(len(starts) == len(ends) == 16 and len(proposals) == 128, 'complete branch/choice population')
        choices = {(r['window'], r['branch'], r['item']): r for r in proposals}
        require(len(choices) == 128, 'unique original branch addresses')
        windows = []
        for w, (start, end, schedule) in enumerate(zip(starts, ends, bank['schedules']['pilot'])):
            require(start['window'] == end['window'] == w and start['contexts'] == schedule['contexts'],
                    'literal original context order')
            commit_seed = address_seed(seed, 'natural-teaching', 'pilot', 'independent_commit', w)
            require(end['commit_seed'] == commit_seed and end['commit_branch'] == commit_seed % 2,
                    'original independent commitment address')
            branches = []
            for branch in (0, 1):
                counts = Counter()
                for item, context in enumerate(schedule['contexts']):
                    row = choices[w, branch, item]
                    require(row['image_id'] == context['image_id']
                            and set(row['menu_task_ids']) == set(context['task_ids'])
                            and row['selected_task_id'] in context['task_ids'], 'original choice belongs to literal menu')
                    counts[tasks[context['image_id'], row['selected_task_id']]['family']] += 1
                branches.append(dict(branch=branch, family_counts={f: counts[f] for f in PACKET_FAMILIES}))
            windows.append(dict(window=w, commit_seed=commit_seed, commit_branch=commit_seed % 2, branches=branches))
        result.append(dict(seed=seed, source_learned_worker=worker,
            initial_roles=rows[0]['initial_roles'], initial_parameter_hashes=rows[0]['initial_parameter_hashes'],
            initial_solver_full_state_sha256=starts[0]['solver_state'],
            windows=windows))
    return dict(schema='semantic-family-control-schedule-v1', workers=result,
                references_loaded=False, source_selection='all original learned branches; counts only',
                family_order=list(PACKET_FAMILIES))


def feasible_family_assignments(contexts, tasks, counts):
    require(len(contexts) == 4 and set(counts) == set(PACKET_FAMILIES)
            and all(type(n) is int and n >= 0 for n in counts.values()) and sum(counts.values()) == 4,
            'complete four-slot family quota')
    menus = [{tasks[c['image_id'], t]['family'] for t in c['task_ids']} for c in contexts]
    require(all(m and m <= set(PACKET_FAMILIES) for m in menus), 'declared packet families')
    result = [list(a) for a in itertools.product(PACKET_FAMILIES, repeat=4)
              if all(f in menu for f, menu in zip(a, menus))
              and all(a.count(f) == counts[f] for f in PACKET_FAMILIES)]
    require(result, 'historical learned choices witness feasible family allocation')
    return result


def semantic_family_assignment(contexts, tasks, counts, seed, window, branch):
    choices = feasible_family_assignments(contexts, tasks, counts)
    draw_seed = address_seed(seed, 'semantic-family-control-v1', 'family-assignment', window, branch)
    selected = random.Random(draw_seed).randrange(len(choices))
    return dict(family_counts=counts, feasible_assignment_count=len(choices),
        feasible_assignments_sha256=canonical_hash(choices), assignment_seed=draw_seed,
        assignment_index=selected, assigned_families=choices[selected],
        assignment_probability=1. / len(choices))


def prepare_semantic_family_control(root, index, path_mappings=None):
    """Actual public bank and literal training-choice admission; no model or references."""
    root = Path(root); cfg = json.loads((root/'config.json').read_text())
    require(semantic_teacher_config(cfg) and cfg['study'] == SEMANTIC_FAMILY_CONTROL_STUDY,
            'separately named family-exposure control')
    validate_workers(cfg); require(type(index) is int and index in (0, 2), 'two fixed family controls')
    source = Path(cfg['source_semantic_training_root']); mappings = dict(path_mappings or {})
    matches = [(Path(a), Path(b)) for a, b in mappings.items() if source == Path(a) or Path(a) in source.parents]
    require(source.is_absolute() and len(matches) <= 1, 'explicit historical training root')
    if matches: source = matches[0][1] / source.relative_to(matches[0][0])
    require(sha(source/'training_admission.json') == cfg['source_training_admission_sha256'] == SEMANTIC_ORIGINAL_ADMISSION_SHA,
            'literal original full training admission')
    admitted = json.loads((source/'training_admission.json').read_text())
    require(sha(source/'config.json') == cfg['source_training_config_sha256'] == admitted['config_sha256']
            and sha(source/'freeze.json') == admitted['source_freeze_sha256'], 'historical configuration and freeze')
    old = json.loads((source/'config.json').read_text())
    allowed = {'study','executed_indices','phase_concurrency','family_control','family_schedule_sha256',
               'source_semantic_training_root','source_training_config_sha256','source_training_admission_sha256'}
    require({k:v for k,v in cfg.items() if k not in allowed} ==
            {k:v for k,v in old.items() if k not in allowed}, 'only the declared family-control configuration changes')
    for key in ('bank_sha256', 'source_facts_sha256', 'source_admission_sha256', 'model', 'pilot',
                'solver_lr', 'proposer_lr', 'proposer_policy', 'packet_reward_mode', 'answer_target_ending',
                'max_solver_tokens', 'max_pixels', 'score_replay_tolerance', 'reference_kl_beta'):
        require(cfg[key] == old[key], 'unchanged original teaching contract: ' + key)
    bank = json.loads((root/'bank.json').read_text())
    images, tasks, schedules, settings, receipt = packet_bank(root, bank, cfg)
    streams = {}; pins = {}
    for worker in (1, 3):
        descriptor = next(r for r in admitted['new_workers'] if r['worker'] == worker)
        path = source/'outputs'/str(worker)/'records.jsonl'
        require(sha(path) == descriptor['records_sha256'], 'literal admitted original learned choices')
        streams[worker] = [json.loads(line) for line in path.read_text().splitlines()]
        pins[str(worker)] = descriptor['records_sha256']
    document = build_semantic_family_schedule(bank, old, admitted, streams)
    require(sha(root/'family_schedule.json') == cfg['family_schedule_sha256']
            and json.loads((root/'family_schedule.json').read_text()) == document,
            'exact aggregate-only projection of every learned branch')
    for worker in document['workers']:
        for row in worker['windows']:
            for branch in row['branches']:
                feasible_family_assignments(schedules[row['window']]['contexts'], tasks, branch['family_counts'])
    return dict(cfg=cfg, images=images, tasks=tasks, schedules=schedules, settings=settings,
        receipt=receipt, document=document, worker=cfg['phase_workers']['pilot'][index],
        source_records_sha256=pins, source_training_root=str(source))


def packet_questions(packet):
    rows = packet['questions']
    require(len(rows) == 4 and packet['question_weights'] == [.25]*4,
            'four equally weighted packet members without omissions')
    require(len({r['task_id'] for r in rows}) == 4 and all(
        r['image_id'] == packet['image_id'] and isinstance(r['question'], str) and r['question']
        and isinstance(r['answers'], list) and len(r['answers']) == 1
        and isinstance(r['answers'][0], str) and r['answers'][0] for r in rows),
        'four distinct questions, each with one canonical conditional target')
    return rows


def packet_menu_prompt(packets):
    require(2 <= len(packets) <= 4, 'bounded nontrivial packet menu')
    choices = [dict(id=str(i+1), questions=[q['question'] for q in packet_questions(p)])
               for i,p in enumerate(packets)]
    return ('Select one image-grounded packet of four questions that will help a visual solver learn. '
            'Return only its numeric id. The choices contain no proposed answers.\n' +
            json.dumps(choices, ensure_ascii=False, separators=(',', ':')))


def semantic_question_json(packet):
    """The action identity used for sorting contains only the four question texts."""
    return json.dumps([q['question'] for q in packet_questions(packet)],
                      ensure_ascii=False, separators=(',', ':'))


def semantic_candidates(packets):
    require(2 <= len(packets) <= 4, 'same finite packet menu')
    keyed = [(semantic_question_json(p).encode('utf-8'), p) for p in packets]
    require(len({key for key, _ in keyed}) == len(keyed),
            'unique semantic action keys; never break ties with menu position or metadata')
    return [p for _, p in sorted(keyed, key=lambda pair: pair[0])]


def semantic_candidate_prompt(packet):
    return ('Assess whether practicing this group would help a visual solver identify '
            'the categories of the marked objects in the image. Answer only YES or NO.'
            '\nQuestion group:\n' + semantic_question_json(packet))


def semantic_candidate_scores(model, image, candidates, guard, prompt_builder=semantic_candidate_prompt):
    """Independent prompts and two native first-token scores, without EOS."""
    prompts = [prompt_builder(p) for p in candidates]
    completions = [[[13602], [8725]] for _ in candidates]
    rows = []
    for prompt, pair in zip(prompts, completions):
        scored = []
        for ids in pair:
            guard(); values = _score(model, image, prompt, ids, 'proposer')
            require(len(values) == 1, 'one native first-token log probability per verbalizer')
            scored.append(values)
        rows.append(scored)
    return prompts, completions, rows, [r[0][0] - r[1][0] for r in rows]


def packet_bank(root, bank, cfg):
    from .scoped_instances import validate_packet_learning_bank
    require(cfg['schema'] == PACKET_SCHEMA and cfg['max_solver_tokens'] == 64
            and cfg['answer_target_ending'] == 'chat_end', 'distinct native packet target contract')
    images,tasks,schedules,settings,receipt = validate_packet_learning_bank(root,bank,cfg)
    require({k:settings[k] for k in ('windows','updates_per_window','batch_size','probe_size',
                                    'runtime_limit_seconds')} ==
            dict(windows=16,updates_per_window=2,batch_size=4,probe_size=16,runtime_limit_seconds=5300),
            'fixed packet horizon, doubled physical target budget and finite wall guard')
    require(receipt['status'] == 'PASS' and receipt['references_loaded'] is False,
            'complete reference-free packet construction receipt')
    for key,p in tasks.items():
        require(key == (p['image_id'],p['packet_id']) and key[0] in images, 'bound packet identity')
        packet_questions(p)
    require(len(schedules) == 16 and all(len(w['contexts']) == 4 and len(w['probes']) == 16
            and w['probes'] == schedules[0]['probes'] for w in schedules), 'fixed packet contexts and probes')
    contexts = [c for w in schedules for c in w['contexts']]
    require(len({c['image_id'] for c in contexts}) == 64
            and len({c['image_id'] for c in schedules[0]['probes']}) == 16, 'distinct train/probe photos')
    for c in contexts:
        require(images[c['image_id']]['split'] == 'train' and 2 <= len(c['task_ids']) <= 4
                and len(set(c['task_ids'])) == len(c['task_ids'])
                and all((c['image_id'],t) in tasks for t in c['task_ids']), 'complete nontrivial training menus')
    for p in schedules[0]['probes']:
        require(images[p['image_id']]['split'] == 'probe' and (p['image_id'],p['task_id']) in tasks,
                'fixed separate training-side probe packets')
    require(Counter(tasks[p['image_id'],p['task_id']]['family'] for p in schedules[0]['probes']) ==
            Counter(category_pair=6,left_of_pair=5,above_pair=5), 'prespecified 6/5/5 probe packet families')
    return images,tasks,schedules,settings,receipt


def packet_admission(root,cfg,receipt):
    require(cfg['schema'] == PACKET_SCHEMA, 'packet release only')
    path = root/'packet_admission.json';value = json.loads(path.read_text())
    require(value['schema'] == 'scoped-packet-admission-v1' and value['status'] == 'RELEASED'
            and value['new_study_release'] is True and value['references_loaded'] is False
            and value['previous_failed_gates_preserved'] is True,
            'separate explicit packet release; no failed-gate alias')
    require(value['config_sha256'] == sha(root/'config.json') and value['freeze_sha256'] == sha(root/'freeze.json')
            and value['bank_sha256'] == sha(root/'bank.json')
            and value['source_bank_receipt_sha256'] == canonical_hash(receipt), 'bound packet inputs and replay')
    for name in ('input_audit_sha256','scientific_protocol_sha256'):
        require(isinstance(value[name],str) and len(value[name]) == 64
                and all(c in '0123456789abcdef' for c in value[name]), 'packet review/protocol pin')
    if semantic_teacher_config(cfg):
        full_credit = cfg['study'] == SEMANTIC_FULL_CREDIT_STUDY
        family_control = cfg['study'] == SEMANTIC_FAMILY_CONTROL_STUDY
        require(value['study'] == cfg['study']
                and value['proposer_policy'] == 'independent_yes_no_v1'
                and (value.get('family_exposure_control') is True
                     and value.get('family_schedule_sha256') == cfg['family_schedule_sha256']
                     and value.get('original_training_admission_sha256') == SEMANTIC_ORIGINAL_ADMISSION_SHA
                     if family_control else value.get('reused_frozen_controls') is True
                     and value.get('original_training_admission_sha256') == SEMANTIC_ORIGINAL_ADMISSION_SHA
                     if full_credit else value['new_matched_frozen_controls'] is True)
                and value['diagnostic_admission_sha256'] ==
                    'b0178135d40a6e1231988c7d2fb8858d273819561093cc5d97a581c118d55bf4',
                'new matched semantic-policy release bound to admitted permutation diagnostic')
    return sha(path)


def packet_reward_mode(cfg):
    """The old packet contract remains all-probe credit, without new role rates."""
    if semantic_teacher_config(cfg):
        return cfg['packet_reward_mode']
    require(cfg.get('proposer_policy') != 'independent_yes_no_v1',
            'independent semantic policy requires its separately named study')
    if cfg.get('study') in PACKET_REWARD_STUDIES:
        mode = PACKET_REWARD_STUDIES[cfg['study']]
        require(cfg.get('schema') == PACKET_SCHEMA and cfg.get('packet_reward_mode') == mode
                and float(cfg.get('solver_lr', 2e-5)) == 2e-5
                and float(cfg.get('proposer_lr', 2e-5)) == 2e-4,
                'exact prospective reward routing with matched solver/proposer rates')
        return mode
    require(cfg.get('packet_reward_mode', 'all') == 'all',
            'restricted reward requires its separately named study')
    return 'all'


def packet_probe_credit(packet, prediction, mode):
    """Route already computed scores; query metadata alone chooses the stratum."""
    require(mode in ('all', 'category_positive'), 'known packet reward mode')
    if mode == 'all':
        return [prediction['score']]  # Preserve the original arithmetic exactly.
    definitions = packet_questions(packet)
    scored = prediction['questions']
    require(len(scored) == 4 and all(a['task_id'] == b['task_id']
            for a,b in zip(definitions,scored)), 'complete ordered packet score identities')
    selected = []
    for definition, row in zip(definitions,scored):
        query = definition['query']
        require(query['family'] in ('category','left_of','above')
                and type(query['negate']) is bool, 'typed frozen query family and polarity')
        if query['family'] == 'category' and query['negate'] is False:
            require(type(row['summed_logp']) in (int,float) and math.isfinite(row['summed_logp']),
                    'finite native positive-category score including message boundary')
            selected.append(row['summed_logp'])
    require(len(selected) == (2 if packet['family'] == 'category_pair' else 0),
            'exact two positive category questions per category packet')
    return [math.fsum(selected)/4]  # Zero unselected terms; retain denominator64.


def packet_log_progress(before,after):
    require(before and len(before) == len(after) and all(type(x) in (int,float)
            and math.isfinite(x) for x in before+after), 'fixed finite packet log-score population')
    gains = [a-b for a,b in zip(after,before)]
    return dict(utility=math.fsum(gains)/len(gains),denominator=len(gains),
                before=math.fsum(before)/len(before),after=math.fsum(after)/len(after),
                packet_increases=sum(x>0 for x in gains),packet_decreases=sum(x<0 for x in gains),
                interpretation='Mean native target log-score progress, conditional on fallible frozen perception; not truth accuracy.')


def packet_score(model,image,packet,guard):
    rows = []
    for index,q in enumerate(packet_questions(packet)):
        guard();prompt = solver_prompt(q['question']);ids = model.target_ids(q['answers'][0])
        require(model.target_eos_id == 248046 and ids[-1] == 248046, 'native chat-end packet target')
        values = _score(model,image,prompt,ids,'solver')
        require(len(values) == len(ids), 'one log probability per target token')
        rows.append(dict(question_index=index,task_id=q['task_id'],question=q['question'],answer=q['answers'][0],
            target_token_ids=ids,token_logprobs=values,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            content_logp=math.fsum(values[:-1]),chat_end_logp=values[-1],summed_logp=math.fsum(values)))
    return dict(questions=rows,score=math.fsum(r['summed_logp'] for r in rows)/4,
        content_logp=math.fsum(r['content_logp'] for r in rows)/4,
        chat_end_logp=math.fsum(r['chat_end_logp'] for r in rows)/4,
        sequence_tokens=sum(len(r['target_token_ids']) for r in rows),question_count=4)


def backward_packet(model,image,packet,weight,tolerance,guard):
    rows = [backward_answers(model,image,q,'set',0,weight/4,tolerance,guard)
            for q in packet_questions(packet)]
    return dict(objective='set',loss_semantics='packet_mean_native_target_ce',question_count=4,
        questions=[dict(question_index=i,task_id=q['task_id'],question=q['question'],**r)
                   for i,(q,r) in enumerate(zip(packet['questions'],rows))],
        loss=math.fsum(r['loss'] for r in rows)/4,weight=weight,
        weighted_loss=math.fsum(r['weighted_loss'] for r in rows),
        maximum_replay_residual=max(r['maximum_replay_residual'] for r in rows),
        calls={k:sum(r['calls'][k] for r in rows) for k in rows[0]['calls']},
        sequence_tokens=sum(r['sequence_tokens'] for r in rows),
        backward_tokens=sum(r['backward_tokens'] for r in rows))


def scoped_workers():
    return [dict(objective='set',proposer=proposer,seed=seed)
            for seed in CONFIRMATION_SEEDS for proposer in ('frozen','learned')]


def scoped_bank(root,bank,cfg):
    """Delegate complete marked-image/task construction to its frozen compiler."""
    from .scoped_instances import validate_learning_bank
    require(cfg['schema']==SCOPED_SCHEMA and cfg['max_solver_tokens']==64
            and cfg['answer_target_ending']=='chat_end','distinct short ID-set supervision')
    images,tasks,schedules,settings,receipt=validate_learning_bank(root,bank,cfg)
    require({k:settings[k] for k in ('windows','updates_per_window','batch_size','probe_size',
                                    'runtime_limit_seconds')}==
            dict(windows=16,updates_per_window=4,batch_size=4,probe_size=16,runtime_limit_seconds=3500),
            'fixed scoped-instance horizon and finite wall guard')
    require(receipt['status']=='PASS' and receipt['references_loaded'] is False,
            'complete reference-free input construction receipt')
    require(len(schedules)==16 and all(len(w['contexts'])==4 and len(w['probes'])==16
            for w in schedules),'complete shared scoped schedules')
    for key,task in tasks.items():
        require(key==(task['image_id'],task['task_id']) and key[0] in images
                and isinstance(task['question'],str) and task['question']
                and isinstance(task['answers'],list) and len(task['answers'])==1
                and isinstance(task['answers'][0],str) and task['answers'][0],
                'one canonical complete-ID-set completion per scoped task')
    for window in schedules:
        require(window['probes']==schedules[0]['probes'] and
                len({(x['image_id'],x['task_id']) for x in window['probes']})==16,
                'same sixteen unique decoded probes for every window')
        for context in window['contexts']:
            require(images[context['image_id']]['split']=='train' and
                    2<=len(context['task_ids'])<=4 and len(set(context['task_ids']))==len(context['task_ids'])
                    and all((context['image_id'],t) in tasks for t in context['task_ids']),
                    'nontrivial finite proposer menus on training images')
        for probe in window['probes']:
            require(images[probe['image_id']]['split']=='probe' and
                    (probe['image_id'],probe['task_id']) in tasks,'fixed separate probe images')
    return images,tasks,schedules,settings,receipt


def scoped_admission(root,cfg,receipt):
    """Separate explicit new study release, never an alias of any failed gate."""
    require(cfg['schema']==SCOPED_SCHEMA,'scoped release only')
    path=root/'scoped_admission.json';value=json.loads(path.read_text())
    require(value['schema']=='scoped-instance-admission-v1' and value['status']=='RELEASED'
            and value['new_study_release'] is True and value['references_loaded'] is False
            and value['previous_failed_gates_preserved'] is True,'explicit scoped-study admission')
    require(value['config_sha256']==sha(root/'config.json') and value['freeze_sha256']==sha(root/'freeze.json')
            and value['bank_sha256']==sha(root/'bank.json')
            and value['source_bank_receipt_sha256']==canonical_hash(receipt),'bound scoped inputs and compiler receipt')
    for name in ('input_audit_sha256','scientific_protocol_sha256'):
        require(isinstance(value[name],str) and len(value[name])==64
                and all(c in '0123456789abcdef' for c in value[name]),'independent review/protocol hash binding')
    return sha(path)


def scoped_self_checks():
    from tempfile import TemporaryDirectory
    from copy import deepcopy
    cfg=dict(schema=SCOPED_SCHEMA,phase_workers=dict(qualify=[],pilot=scoped_workers()))
    validate_workers(cfg);negative=0
    def reject(fn):
        nonlocal negative
        try:fn()
        except (RuntimeError,ValueError,KeyError):negative+=1
        else:raise AssertionError('invalid scoped fixture admitted')
    changed=deepcopy(cfg);changed['phase_workers']['pilot'].pop();reject(lambda:validate_workers(changed))
    changed=deepcopy(cfg);changed['phase_workers']['qualify']=[scoped_workers()[0]];reject(lambda:validate_workers(changed))
    with TemporaryDirectory() as directory:
        root=Path(directory)
        for name,obj in [('config.json',cfg),('freeze.json',{}),('bank.json',{})]:save_json(root/name,obj)
        receipt=dict(status='PASS',references_loaded=False)
        admission=dict(schema='scoped-instance-admission-v1',status='RELEASED',new_study_release=True,
            references_loaded=False,previous_failed_gates_preserved=True,config_sha256=sha(root/'config.json'),
            freeze_sha256=sha(root/'freeze.json'),bank_sha256=sha(root/'bank.json'),
            source_bank_receipt_sha256=canonical_hash(receipt),input_audit_sha256='1'*64,scientific_protocol_sha256='2'*64)
        save_json(root/'scoped_admission.json',admission);scoped_admission(root,cfg,receipt)
        for key,value in [('schema','natural-sparse-admission-v1'),('status','PASS'),('new_study_release',False),
            ('references_loaded',True),('previous_failed_gates_preserved',False),('bank_sha256','0'*64),
            ('source_bank_receipt_sha256','0'*64),('input_audit_sha256','missing')]:
            (root/'scoped_admission.json').write_text(json.dumps(dict(admission,**{key:value})))
            reject(lambda:scoped_admission(root,cfg,receipt))
    return dict(status='PASS',negative_admission_cases=negative,scoped_workers=len(scoped_workers()),
                no_qualification_or_old_gate_alias=True,native_model_loaded=False)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False).encode()).hexdigest()


def logsumexp(values):
    require(values and all(math.isfinite(x) for x in values), 'nonempty finite scores')
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in values))


def objective_coefficients(scores, objective, selected):
    """Exact loss and derivatives with respect to SUMMED completion logps."""
    require(objective in OBJECTIVES and scores and
            type(selected) is int and 0 <= selected < len(scores), 'supported target objective')
    normalizer = logsumexp(scores)
    if objective == 'single':
        return -scores[selected], [-float(i == selected) for i in range(len(scores))]
    return -normalizer, [-math.exp(x - normalizer) for x in scores]


def menu_prompt(tasks):
    require(1 <= len(tasks) <= 4, 'bounded nonempty question menu')
    choices = [dict(id=str(i + 1), question=row['question']) for i, row in enumerate(tasks)]
    return ('Select one image-grounded question that will help a visual solver learn. '
            'Return only its numeric id. The choices contain no proposed answers.\n' +
            json.dumps(choices, ensure_ascii=False, separators=(',', ':')))


def canonical_answer(raw, vocabulary):
    """Complete category identity with frozen case/space/punctuation handling."""
    if raw.get('terminated') is not True or not isinstance(raw.get('text'), str):
        return None
    def normalized(text):
        return ' '.join(unicodedata.normalize('NFC', text).casefold().split())
    mapping = {normalized(answer): answer for answer in vocabulary}
    require(len(mapping) == len(vocabulary), 'distinct normalized canonical categories')
    value = normalized(raw['text'])
    if value.endswith('.'):
        value = value[:-1].rstrip()
    return mapping.get(value)


def generate_answer(model, image, task, vocabulary, max_tokens=64):
    """Label-free shared inference for a bank task or another canonical question.

    ``task`` supplies question:str and answers:list[str] from cached evidence;
    the latter is used only AFTER generation. Empty answers are allowed. The
    caller adds population addressing, image identity, stage and native receipt.
    """
    prompt = solver_prompt(task['question'])
    raw = model.generation(image, prompt, max_new_tokens=max_tokens, role='solver')
    answer = canonical_answer(raw, vocabulary)
    return dict(question=task['question'], answers=task['answers'], raw=raw,
                answer=answer, supported=answer is not None and answer in task['answers'],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


def signed_progress(before, after):
    require(len(before) == len(after) and before, 'fixed nonempty probe denominator')
    require(all(type(v) is bool for v in before + after), 'binary supported-answer credit')
    repairs = sum(not b and a for b, a in zip(before, after))
    regressions = sum(b and not a for b, a in zip(before, after))
    return dict(utility=(repairs - regressions) / len(before), repairs=repairs,
                regressions=regressions, denominator=len(before),
                before=sum(before), after=sum(after))


def _score(model, image, prompt, ids, role):
    values = model.sequence_logps(image, prompt, ids, role=role, grad=False)
    row = values.detach().cpu().double().tolist()
    del values
    require(row and all(math.isfinite(v) and v <= 1e-6 for v in row), 'finite token logps')
    return row


def backward_answers(model, image, task, objective, selected, weight, tolerance, guard):
    """Score and immediately replay one graph at a time, including zero terms.

    Zero-coefficient backward calls in the single-answer arm deliberately match
    the set arm's physical target exposures. No extra target supplies gradients.
    """
    require(model.target_eos_id == 248046 and weight > 0, 'native chat-ending target and positive weight')
    prompt = solver_prompt(task['question'])
    ids = [model.target_ids(answer) for answer in task['answers']]
    require(len({tuple(x) for x in ids}) == len(ids), 'distinct canonical completion events')
    calls = dict(model.calls)
    scores, token_scores = [], []
    for target in ids:
        guard()
        row = _score(model, image, prompt, target, 'solver')
        token_scores.append(row)
        scores.append(math.fsum(row))
    loss, coefficients = objective_coefficients(scores, objective, selected)
    require(math.isfinite(loss) and loss >= -tolerance, 'nonnegative finite canonical-event loss')
    residual = 0.
    for target, expected, coefficient in zip(ids, token_scores, coefficients):
        guard()
        lp = model.sequence_logps(image, prompt, target, role='solver', grad=True)
        actual = lp.detach().cpu().double().tolist()
        residual = max(residual, max(abs(a - b) for a, b in zip(actual, expected)))
        value = lp.double().sum() * (weight * coefficient)
        value.backward()
        del value, lp
        model.finish_backward()
    require(residual <= tolerance, 'native answer-score replay residual')
    delta = {key: model.calls[key] - calls[key] for key in calls}
    require(delta == dict(generation=0, sequence=2 * len(ids), backward=len(ids),
                          solver_optimizer=0, proposer_optimizer=0), 'matched answer exposures')
    return dict(objective=objective, selected_answer=task['answers'][selected], selected_index=selected,
                answers=task['answers'], target_token_ids=ids, token_logprobs=token_scores,
                summed_scores=scores, loss=loss, coefficients=coefficients, weight=weight,
                weighted_loss=loss * weight, maximum_replay_residual=residual, calls=delta,
                sequence_tokens=2*sum(map(len, ids)), backward_tokens=sum(map(len, ids)))


def query_family(query):
    if query.relation == 'entirely_left_of':
        return 'left_of'
    if query.relation == 'entirely_above':
        return 'above'
    return 'any_count' if query.region == 'any' else 'region_count'


def confirmation_config(cfg):
    require(cfg['schema'] in ('natural-teaching-v1', CONFIRMATION_SCHEMA, SPARSE_SCHEMA),
            'separately named prospective training schema')
    return cfg['schema'] in (CONFIRMATION_SCHEMA, SPARSE_SCHEMA)


def validate_workers(cfg):
    if cfg['schema'] == CONJUNCTION_TEACHER_SCHEMA:
        if cfg['study'] == CONJUNCTION_SCALE_STUDY:
            roster = cfg['phase_workers']['pilot']
            hashes = {w['source_worker']:w['source_checkpoint_sha256'] for w in roster}
            require(set(hashes) == {0,1,2,6,7,8}
                    and all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef') for h in hashes.values())
                    and conjunction_teacher_config(cfg) and roster == scale_workers(hashes)
                    and cfg['phase_workers']['qualify'] == [] and cfg['phase_concurrency']['pilot'] == 6,
                    'six paired original-history scale endpoints')
            return
        expected = conjunction_workers()
        if cfg['study'] == CONJUNCTION_DEFICIT_STUDY:
            roster = cfg['phase_workers']['pilot']
            hashes = {w['source_worker']:w['source_checkpoint_sha256'] for w in roster}
            require(len(roster)==9 and set(hashes)=={0,1,2} and all(isinstance(h,str) and len(h)==64
                    and set(h)<=set('0123456789abcdef') for h in hashes.values()), 'three exact H128 parents')
            expected = deficit_workers(hashes)
        if cfg['study'] == CONJUNCTION_DEPLOYMENT_STUDY:
            roster=cfg['phase_workers']['pilot']
            require(len(roster)==3,'three fixed policy deployments')
            solver={w['source_worker']:w['source_checkpoint_sha256'] for w in roster}
            proposer={w['proposer_source_worker']:w['proposer_checkpoint_sha256'] for w in roster}
            require(set(solver)=={0,1,2} and set(proposer)=={0,2,4}
                    and all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')
                            for h in list(solver.values())+list(proposer.values())), 'three literal pairs of role sources')
            expected=policy_deployment_workers(solver,proposer)
        if cfg['study'] == CONJUNCTION_HORIZON_STUDY:
            roster = cfg['phase_workers']['pilot']
            require(len(roster) == 9, 'nine fixed continuation cells')
            hashes = {w['source_worker']:w['source_checkpoint_sha256'] for w in roster}
            require(set(hashes) == set(range(6)) and all(isinstance(h,str) and len(h) == 64
                    and set(h) <= set('0123456789abcdef') for h in hashes.values()), 'six exact parent pins')
            expected = conjunction_horizon_workers(hashes)
        require(conjunction_teacher_config(cfg) and cfg['phase_workers']['qualify'] == []
                and cfg['phase_workers']['pilot'] == expected
                and cfg['phase_concurrency']['pilot'] == 1,
                'three exact matched conjunction seeds without separate qualifiers')
        return
    if cfg['schema']==PACKET_SCHEMA:
        expected = semantic_family_workers() if cfg.get('study') == SEMANTIC_FAMILY_CONTROL_STUDY else packet_workers()
        require(cfg['phase_workers']['qualify']==[] and cfg['phase_workers']['pilot']==expected,
                'four exact packet fits without separate qualifiers')
        return
    if cfg['schema']==SCOPED_SCHEMA:
        require(cfg['phase_workers']['qualify']==[] and cfg['phase_workers']['pilot']==scoped_workers(),
                'four exact scoped fits without separate qualifiers')
        return
    confirmation = confirmation_config(cfg)
    expected_qual = ([dict(objective='set', proposer='learned', seed=seed)
                      for seed in CONFIRMATION_SEEDS] if confirmation else
                     [dict(objective=o, proposer='learned', seed=2026091903) for o in OBJECTIVES])
    require(cfg['phase_workers']['qualify'] == expected_qual, 'two prescribed qualification workers')
    expected_pilot = ({('set', p, s) for p in PROPOSERS for s in CONFIRMATION_SEEDS}
                      if confirmation else
                      {(o, p, s) for o in OBJECTIVES for p in PROPOSERS for s in (2026091903, 2026091904)})
    roster = cfg['phase_workers']['pilot']
    require(len(roster) == len(expected_pilot) and
            {(w['objective'], w['proposer'], w['seed']) for w in roster} == expected_pilot,
            'complete prescribed two-seed worker roster')


def validate_bank(root, bank, cfg, mode, return_selection=False):
    """Authenticate image identities and replay only detector-derived support."""
    from PIL import Image, ImageOps
    confirmation = confirmation_config(cfg)
    sparse = cfg['schema'] == SPARSE_SCHEMA
    require(bank.get('schema') == ('natural-sparse-bank-v1' if sparse else
                                  'natural-selected-bank-v1' if confirmation else
                                  'natural-evidence-bank-v1'), 'natural evidence bank schema')
    selected_receipt = None
    if sparse:
        from .natural_sparse import validate_sparse_bank
        selected_receipt = validate_sparse_bank(root, bank)
        require(selected_receipt.get('status') == 'PASS', 'complete raw sparse support replay passed')
    elif confirmation:
        from .natural_data import validate_selected_bank
        selected_receipt = validate_selected_bank(root, bank)
        require(selected_receipt.get('status') == 'PASS', 'complete selected-support replay passed')
    vocabulary = bank['vocabulary']
    require(vocabulary and len(vocabulary) == len(set(vocabulary)) and
            all(isinstance(x, str) and x == x.strip() and '\n' not in x for x in vocabulary),
            'fixed unique canonical answer vocabulary')
    require(cfg['answer_target_ending'] == 'chat_end' and float(cfg['reference_kl_beta']) == 0.,
            'explicit aligned targets and no unimplemented reference KL')
    evidence = bank['evidence_contract']
    require(set(evidence) == {'threshold', 'margin', 'max_detections', 'max_detections_per_category'}
            and evidence == dict(threshold=.35, margin=.01, max_detections=1700,
                                 max_detections_per_category=100), 'frozen witness contract')
    witness_options = {key: evidence[key] for key in ('threshold', 'margin', 'max_detections')}
    images, tasks, rgb_splits = {}, {}, {}
    for row in bank['images']:
        identity = row['image_id']
        require(identity not in images and row['split'] in ('train', 'probe', 'verification', 'eval'),
                'unique split image')
        if row['split'] not in ('train', 'probe'):
            continue  # Holdout image bytes/facts/tasks never enter this trainer.
        path = root / row['image_path']
        require(path.is_file() and sha(path) == row['image_sha256'], 'frozen image file identity')
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
            rgb = hashlib.sha256(image.tobytes()).hexdigest()
            image.close()
        require(rgb == row['image_rgb_sha256'], 'frozen RGB identity')
        require(rgb not in rgb_splits or rgb_splits[rgb] == row['split'], 'RGB-disjoint image splits')
        rgb_splits[rgb] = row['split']
        images[identity] = row
        require(max(Counter(x['label'] for x in row['facts']).values(), default=0) <= 100,
                'per-category retained-fact limit')
        require(len(row['tasks']) == 315 and
                Counter(t['family'] for t in row['tasks']) ==
                Counter(any_count=3, region_count=6, left_of=153, above=153),
                'full compiled task population, including unsupported tasks')
        for task in row['tasks']:
            key = identity, task['task_id']
            require(key not in tasks, 'unique per-image task identity')
            query = Query.from_dict(task['query'])
            require(task['question'] == question(query, vocabulary) and task['family'] == query_family(query),
                    'compiler-bound question and family')
            support = certificates(query, row['facts'], vocabulary, **witness_options)
            expected = [a for a in vocabulary if a in support]
            require(task['answers'] == expected, 'exact ordered detector-supported answers')
            if confirmation:
                admitted = task['admitted_answers']
                require(admitted == [a for a in expected if a in admitted],
                        'ordered admitted support is a subset of original certificates')
                if sparse:
                    require(admitted == expected, 'sparse study retains every raw supported answer')
                tasks[key] = {**task, 'answers': admitted}
            else:
                tasks[key] = task
    schedules = bank['schedules'][mode]
    settings = cfg['qualification' if mode == 'qualify' else 'pilot']
    require(len(schedules) == settings['windows'] == (2 if mode == 'qualify' else 16)
            and settings['updates_per_window'] == 4 and settings['batch_size'] == 4
            and settings['probe_size'] == (32 if confirmation else 16),
            'declared learning windows')
    require(cfg['max_solver_tokens'] == 64 and cfg['score_replay_tolerance'] == 1e-5,
            'qualified native decoding and replay bounds')
    for window in schedules:
        require(len(window['contexts']) == settings['batch_size'] and
                len(window['probes']) == settings['probe_size'], 'fixed context/probe populations')
        for context in window['contexts']:
            require(images[context['image_id']]['split'] == 'train' and context['family'] in FAMILIES,
                    'training-only proposer context')
            menu = context['task_ids']
            require((2 if confirmation else 1) <= len(menu) <= 4 and len(menu) == len(set(menu)),
                    'bounded fixed menu; no redrawing')
            require(all(tasks[context['image_id'], task_id]['family'] == context['family'] and
                        tasks[context['image_id'], task_id]['answers'] for task_id in menu),
                    'same-family supported candidate menu')
            require(menu == images[context['image_id']]['menus'][context['family']],
                    'complete frozen hashed menu; no context-specific filtering')
        require(Counter(x['family'] for x in window['contexts']) == Counter(FAMILIES),
                'one training context in every family')
        require(len({(x['image_id'], x['task_id']) for x in window['probes']}) == len(window['probes']),
                'unique fixed probes within a window')
        for probe in window['probes']:
            require(images[probe['image_id']]['split'] == 'probe' and
                    tasks[probe['image_id'], probe['task_id']]['answers'], 'image-disjoint supported probes')
        require(Counter(tasks[x['image_id'], x['task_id']]['family'] for x in window['probes']) ==
                Counter({family: 8 if confirmation else 4 for family in FAMILIES}),
                'fixed balanced probes per query family')
        if confirmation:
            require(all(len({x['image_id'] for x in window['probes']
                             if tasks[x['image_id'], x['task_id']]['family'] == family}) == 8
                        for family in FAMILIES), 'eight distinct probe images per family; no redrawing')
            require(window['probes'] == bank['schedules']['qualify'][0]['probes'] ==
                    bank['schedules']['pilot'][0]['probes'],
                    'qualification and all fits share the same ordered probe population')
        require(window['probes'] == schedules[0]['probes'], 'same fixed reward probe bank every window')
    result = images, tasks, schedules, settings
    return (*result, selected_receipt) if return_selection else result


def validate_confirmation_verification(root, cfg, selected_receipt):
    """A separate aggregate-only release; no annotations are read by training."""
    require(confirmation_config(cfg), 'new independent-confirmation contract')
    path = root / 'verification_admission.json'
    admission = json.loads(path.read_text())
    if cfg['schema'] == SPARSE_SCHEMA:
        require(admission.get('schema') == 'natural-sparse-evidence-admission-v1'
                and admission.get('status') == 'PASS_DEVELOPMENT_PREREQUISITES'
                and admission.get('prior_comparison_gate_passed') is False
                and all(admission.get(key) is True for key in
                        ('sparse_precision_observation_bound', 'source_specific_complementarity_passed',
                         'data_usability_passed')),
                'separate sparse development prerequisites; old comparison failure preserved')
    else:
        require(admission.get('schema') == 'natural-confirmation-verification-admission-v1'
                and admission.get('status') == 'PASS'
                and all(admission.get(key) is True for key in
                        ('verification_gate_passed', 'fresh_complementarity_passed', 'data_usability_passed')),
                'selected-support verification, fresh complementarity and data usability all passed')
    for name in ('config', 'bank', 'freeze'):
        require(admission[name + '_sha256'] == sha(root / (name + '.json')),
                'independent verification admission binds current ' + name)
    require(admission['selected_bank_receipt_sha256'] == canonical_hash(selected_receipt),
            'admission binds the complete selected-support replay receipt')
    for name in ('verification', 'complementarity'):
        relative = Path(admission[name + '_readout_path'])
        require(not relative.is_absolute() and '..' not in relative.parts,
                'run-relative aggregate-only confirmation readout')
        require(sha(root / relative) == admission[name + '_readout_sha256'],
                'independent confirmation aggregate hash')
    return sha(path)


def validate_pilot_admission(root, cfg):
    """A completed but scientifically failed qualification cannot release fits."""
    sparse = cfg.get('schema') == SPARSE_SCHEMA
    confirmation = cfg.get('schema') in (CONFIRMATION_SCHEMA, SPARSE_SCHEMA)
    path = root / ('sparse_admission.json' if sparse else
                   'confirmation_admission.json' if confirmation else 'qualification_admission.json')
    require(path.is_file(), 'explicit verification and qualification admission required')
    admission = json.loads(path.read_text())
    if sparse:
        require(admission.get('status') == 'PASS'
                and admission.get('sparse_development_prerequisites_passed') is True
                and admission.get('prior_comparison_gate_passed') is False,
                'sparse prerequisites passed without relabeling failed comparison')
    else:
        require(admission.get('status') == 'PASS' and admission.get('verification_gate_passed') is True,
                'independent verification gate passed')
    if confirmation:
        require(admission.get('schema') == ('natural-sparse-training-admission-v1' if sparse else
                                            'natural-confirmation-training-admission-v1')
                and admission['verification_admission_sha256'] == sha(root/'verification_admission.json'),
                'separate independently verified confirmation release')
    for name in ('config', 'bank', 'freeze'):
        require(admission[name + '_sha256'] == sha(root / (name + '.json')), 'admission binds current ' + name)
    digest = admission['verification_readout_sha256']
    require(isinstance(digest, str) and len(digest) == 64 and
            all(c in '0123456789abcdef' for c in digest), 'verification readout provenance')
    if 'verification_readout_path' in admission:
        reference_path = Path(admission['verification_readout_path'])
        require(not reference_path.is_absolute() and '..' not in reference_path.parts,
                'run-relative aggregate verification readout')
        require(sha(root / reference_path) == digest, 'aggregate verification readout hash')
    records = admission['qualifications']
    require(len(records) == 2 and {x['worker'] for x in records} == {0, 1},
            'both objective qualifications admitted exactly once')
    for item in records:
        directory = root / 'qualification' / str(item['worker'])
        require(sha(directory / 'complete.json') == item['complete_sha256'] and
                sha(directory / 'records.jsonl') == item['records_sha256'], 'native qualification bytes')
        receipt = json.loads((directory / 'complete.json').read_text())
        worker = cfg['phase_workers']['qualify'][item['worker']]
        require(receipt['status'] == 'COMPLETE' and receipt['implementation_pass'] is True
                and receipt['qualification'] is True and receipt['qualification_status'] == 'QUALIFIED'
                and receipt['job_id'] == item['job_id']
                and receipt['objective'] == worker['objective'] and receipt['proposer'] == 'learned'
                and receipt['seed'] == worker['seed'], 'completed owned matched qualification')
        require(receipt['records_sha256'] == item['records_sha256'] and
                sha(directory / 'checkpoint.pt') == receipt['checkpoint_sha256'], 'native qualified checkpoint binding')
        for name in ('config', 'bank', 'freeze'):
            require(receipt[name + '_sha256'] == admission[name + '_sha256'], 'same prospective qualification contract')
        require(receipt['nonzero_updates']['solver'] > 0 and receipt['nonzero_updates']['proposer'] > 0
                and any(x != 0. for x in receipt['utility_differences']),
                'actual solver/proposer learning and nonzero branch contrast')
        if confirmation:
            require(receipt['schema'] == cfg['schema'] and receipt['objective'] == 'set'
                    and receipt['verification_admission_sha256'] == admission['verification_admission_sha256']
                    and any(value > 0. for value in receipt['utilities'])
                    and receipt['admission']['some_positive_supported_progress'] is True,
                    'both confirmation seeds exhibit signed supported-answer improvement')
            require(all(receipt['committed_parameter_changes'][role] is True and
                        receipt['initial_parameter_hashes'][role] != receipt['final_parameter_hashes'][role]
                        for role in ('solver', 'proposer')),
                    'committed solver and proposer parameters changed, excluding optimizer state')
        require(receipt['objective'] != 'set' or receipt['set_arm_multivalued_target_exercised'] is True,
                'native set qualification exercised more than one supported target')
        require(receipt['logical_steps'] == dict(solver=8, proposer=2)
                and receipt['calls']['solver_optimizer'] == 16
                and receipt['calls']['proposer_optimizer'] == 2, 'complete native qualification horizon')
    return sha(path)


class ScaleDistributed:
    """Four independent replicas; explicit SUM gradients, never DDP averaging.

    Native processes each see one GCD. Gloo carries CPU snapshots/metadata;
    NCCL carries gradients. The explicit gloo gradient backend is CPU-test only.
    """
    def __init__(self, backend='nccl', cpu_qualification=False):
        import datetime
        import torch
        import torch.distributed as dist
        self.torch, self.dist = torch, dist
        self.rank = int(os.environ['RANK']); self.world_size = int(os.environ['WORLD_SIZE'])
        require(self.world_size == 4 and self.rank in range(4), 'exact four-rank fit')
        require(backend == 'nccl' or (backend == 'gloo' and cpu_qualification), 'explicit native or CPU-test backend')
        require(not dist.is_initialized(), 'one fresh process group per fit')
        timeout = datetime.timedelta(seconds=120)
        dist.init_process_group(backend=backend, init_method='env://', timeout=timeout)
        self.objects = dist.new_group(ranks=list(range(4)), backend='gloo', timeout=timeout)
        self.branches = [dist.new_group(ranks=[2*b,2*b+1], backend=backend, timeout=timeout) for b in range(2)]
        self.branch = self.rank // 2
        self.leader = self.rank == 0
    def gather(self, value):
        values = [None]*4
        self.dist.all_gather_object(values, value, group=self.objects)
        return values
    def broadcast(self, value, source=0):
        values = [value if self.rank == source else None]
        self.dist.broadcast_object_list(values, src=source, group=self.objects)
        return values[0]
    def barrier(self):
        self.dist.barrier(group=self.objects)
    def sum_gradients(self, model, role, branch=None):
        group = self.branches[branch] if branch is not None else None
        # Complete FP32 buffers, fixed parameter order, no division by rank count.
        for _, parameter in model.named[role]:
            require(parameter.grad is not None and parameter.grad.dtype == self.torch.float32
                    and bool(self.torch.isfinite(parameter.grad).all()), 'complete finite FP32 rank gradient')
            self.dist.all_reduce(parameter.grad, op=self.dist.ReduceOp.SUM, group=group)
    def close(self):
        self.dist.destroy_process_group()


def collect_scale_window(model, prepared, window, global_window, open_image,
                         guard=lambda:None, live=lambda *a,**k:None, distributed=None):
    """One unchanged paired-progress window, with serial or four-rank execution.

    Returns canonical serial-order events and unique-update counters. Physical
    rank counters separately include each replica optimizer application. All
    completion/probe/replay calls occur once overall in either execution mode.
    """
    cfg, worker, tasks, images = (prepared[k] for k in ('cfg','worker','tasks','images'))
    objective = worker.get('objective', 'set')
    require(objective in ('set','single') and len(window['contexts']) == 4 and len(window['probes']) == 64
            and prepared['settings']['updates_per_window'] == 2, 'fixed original paired-window population')
    rank = distributed.rank if distributed else 0
    world = 4 if distributed else 1
    seed, proposer = worker['seed'], worker['proposer']
    w = global_window; calls_before = dict(model.calls)
    def gather(rows):
        return [r for part in distributed.gather(rows) for r in part] if distributed else rows
    def role_hash(role):
        return state_hash(model.capture_role(role,include_rng=False))
    incoming = model.capture_role('solver'); incoming_hash = state_hash(incoming)
    incoming_p = role_hash('proposer'); initial_steps = dict(model.steps)
    if distributed:
        fingerprints = distributed.gather(dict(solver=incoming_hash,proposer=state_hash(model.capture_role('proposer')),
                                               calls=calls_before))
        require(all(x == fingerprints[0] for x in fingerprints), 'identical incoming full roles and canonical counters')
    def probes(stage, branch=None):
        local = []
        for item, address in enumerate(window['probes']):
            if distributed and item % (4 if branch is None else 2) != (rank if branch is None else rank%2):
                continue
            guard(); live(stage,window=w,branch=branch,item=item)
            identity, task_id = address['image_id'], address['task_id']
            with open_image(identity) as image:
                prediction = conjunction_set_score(model,image,tasks[identity,task_id],cfg['score_replay_tolerance'],guard)
            local.append(dict(kind='conjunction_probe_score',stage=stage,window=w,branch=branch,item=item,
                split=images[identity]['split'],image_id=identity,task_id=task_id,
                image_rgb_sha256=images[identity]['image_rgb_sha256'],**prediction))
        return local
    before_events = sorted(gather(probes('probe_before')),key=lambda r:r['item'])
    require([r['item'] for r in before_events] == list(range(64)), 'complete unique incoming probe scores')
    before = [r['score'] for r in before_events]
    menu_rows = []
    for item, context in enumerate(window['contexts']):
        if distributed and item != rank: continue
        guard(); identity = context['image_id']
        candidates = conjunction_candidates([tasks[identity,t] for t in context['task_ids']])
        with open_image(identity) as image:
            prompts, completions, lps, scores = semantic_candidate_scores(model,image,candidates,guard,conjunction_candidate_prompt)
        logz = logsumexp(scores); probabilities = [math.exp(x-logz) for x in scores]
        ids = [t['task_id'] for t in candidates]
        actions, events = [], []
        for branch in range(2):
            draw_seed = address_seed(seed,'natural-teaching','pilot','proposal',w,item,branch)
            threshold = random.Random(draw_seed).random(); cumulative = 0.; selected = len(ids)-1
            for j,p in enumerate(probabilities):
                cumulative += p
                if threshold < cumulative: selected = j; break
            target_seed = address_seed(seed,'natural-teaching','pilot','target',w,item,branch)
            answer_index = random.Random(target_seed).randrange(len(candidates[selected]['answers']))
            action = dict(image_id=identity,task_id=ids[selected],selected_index=selected,
                token_ids=completions[selected],token_logprobs=lps[selected],prompt=prompts[selected],
                answer_index=answer_index,target_seed=target_seed)
            actions.append(action)
            events.append(dict(kind='proposal',window=w,branch=branch,item=item,image_id=identity,
                family=context['family'],menu_task_ids=ids,menu_token_ids=completions,menu_token_logprobs=lps,
                menu_summed_scores=scores,menu_answer_counts=[len(t['answers']) for t in candidates],
                probabilities=probabilities,draw_seed=draw_seed,draw_uniform=threshold,
                selected_task_id=action['task_id'],selected_index=selected,selected_log_probability=scores[selected]-logz,
                selected_answer_index=answer_index,target_seed=target_seed,prompt=action['prompt'],
                prompt_sha256=hashlib.sha256(action['prompt'].encode()).hexdigest(),
                proposer_policy='independent_yes_no_v1',menu_score_semantics='single_next_token_yes_no_log_odds',
                source_menu_task_ids=context['task_ids'],candidate_prompts=prompts,
                candidate_prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                canonical_question_json=[conjunction_question_json(t) for t in candidates],
                verbalizer_token_ids=[13602,8725],verbalizer_signs=[1.,-1.],
                image_rgb_sha256=images[identity]['image_rgb_sha256']))
        menu_rows.append(dict(item=item,actions=actions,events=events,size=len(ids)))
    menus = sorted(gather(menu_rows),key=lambda r:r['item'])
    require([r['item'] for r in menus] == list(range(4)), 'four complete unique image menus')
    batches = [[m['actions'][b] for m in menus] for b in range(2)]
    require(role_hash('proposer') == incoming_p and
            role_hash('solver') == state_hash({k:v for k,v in incoming.items() if k!='rng'}), 'scores preserve both roles')
    local_training, local_after, local_endpoints = [], [], []
    for branch in ([distributed.branch] if distributed else range(2)):
        model.restore_role(incoming)
        for update in range(2):
            model.activate('solver'); model.model.zero_grad(set_to_none=True)
            for item,action in enumerate(batches[branch]):
                if distributed and item%2 != rank%2: continue
                guard(); live('solver_backward',window=w,branch=branch,update=update,item=item)
                task = tasks[action['image_id'],action['task_id']]
                with open_image(action['image_id']) as image:
                    info = backward_answers(model,image,task,objective,action['answer_index'],.25,cfg['score_replay_tolerance'],guard)
                local_training.append(dict(kind='solver_example',window=w,branch=branch,update=update,item=item,
                    image_id=action['image_id'],task_id=action['task_id'],question=task['question'],
                    image_rgb_sha256=images[action['image_id']]['image_rgb_sha256'],**info))
            if distributed: distributed.sum_gradients(model,'solver',branch)
            norm = model.step('solver')
            if not distributed or rank%2 == 0:
                local_training.append(dict(kind='solver_step',window=w,branch=branch,update=update,
                    gradient_norm=norm,step=dict(model.last_step)))
        require(role_hash('proposer') == incoming_p,'solver updates preserve proposer')
        local_after.extend(probes('probe_after',branch))
        if not distributed or rank%2 == 0:
            endpoint = model.capture_role('solver')
            local_endpoints.append(dict(branch=branch,endpoint=endpoint))
    training = gather(local_training); after_events = gather(local_after)
    if distributed:
        branch_hashes = distributed.gather(state_hash(model.capture_role('solver')))
        require(branch_hashes[0] == branch_hashes[1] and branch_hashes[2] == branch_hashes[3],
                'each branch pair has identical full solver and Adam/RNG state')
    # CPU snapshots are broadcast once per branch. No live CUDA tensor aliases.
    endpoints = sorted(gather(local_endpoints),key=lambda r:r['branch'])
    require([e['branch'] for e in endpoints] == [0,1], 'both complete branch endpoints')
    results = []
    for branch in range(2):
        rows = sorted([r for r in after_events if r['branch']==branch],key=lambda r:r['item'])
        require([r['item'] for r in rows] == list(range(64)), 'complete fixed post-update probe denominator')
        results.append(conjunction_log_progress(before,[r['score'] for r in rows]))
    delta = results[0]['utility']-results[1]['utility']
    commit_seed = address_seed(seed,'natural-teaching','pilot','independent_commit',w); commit = commit_seed%2
    model.restore_role(endpoints[commit]['endpoint']); committed_solver = role_hash('solver')
    model.activate('proposer'); model.model.zero_grad(set_to_none=True)
    local_actor = []
    for branch,actions in enumerate(batches):
        paired = (-.5 if branch==0 else .5)*delta; coefficient = paired if proposer=='learned' else 0.
        for item,action in enumerate(actions):
            if distributed and (4*branch+item)%4 != rank: continue
            for j,sign,name in ((0,1.,'YES'),(1,-1.,'NO')):
                guard(); live('proposer_backward',window=w,branch=branch,item=item,verbalizer=name)
                target, recorded = action['token_ids'][j],action['token_logprobs'][j]
                with open_image(action['image_id']) as image:
                    lp = model.sequence_logps(image,action['prompt'],target,role='proposer',grad=True)
                    values = lp.detach().cpu().double().tolist()
                    require(len(values)==len(recorded),'complete proposer replay')
                    residual = max(abs(a-b) for a,b in zip(values,recorded))
                    require(residual <= cfg['score_replay_tolerance'],'unchanged proposer score replay')
                    loss = coefficient*sign*lp.double().sum(); loss_value = float(loss.detach())
                    loss.backward(); del loss,lp; model.finish_backward()
                local_actor.append(dict(kind='proposer_score',window=w,branch=branch,item=item,
                    image_id=action['image_id'],task_id=action['task_id'],coefficient=coefficient*sign,
                    paired_coefficient=paired*sign,token_ids=target,token_logprobs=values,verbalizer=name,
                    verbalizer_sign=sign,action_coefficient=coefficient,action_paired_coefficient=paired,
                    proposer_policy='independent_yes_no_v1',prompt_sha256=hashlib.sha256(action['prompt'].encode()).hexdigest(),
                    loss=loss_value,hypothetical=proposer=='frozen',maximum_replay_residual=residual))
    actor = sorted(gather(local_actor),key=lambda r:(r['branch'],r['item'],0 if r['verbalizer']=='YES' else 1))
    p_norm=p_step=None
    if proposer == 'learned':
        if distributed: distributed.sum_gradients(model,'proposer')
        p_norm=model.step('proposer');p_step=dict(model.last_step)
    else:
        model.model.zero_grad(set_to_none=True)
        require(role_hash('proposer')==incoming_p,'full frozen proposer identity')
    require(role_hash('solver')==committed_solver and state_hash(incoming)==incoming_hash,'immutable solver transaction')
    full_states = {r:state_hash(model.capture_role(r)) for r in model.named}
    if distributed:
        copies = distributed.gather(full_states)
        require(all(x==copies[0] for x in copies),'all replicas retain identical committed roles and RNG')
    physical = {k:model.calls[k]-calls_before[k] for k in model.calls}
    per_rank = distributed.gather(physical) if distributed else [physical]
    physical_sum = {k:sum(row[k] for row in per_rank) for k in physical}
    canonical = dict(physical_sum,solver_optimizer=4,proposer_optimizer=1 if proposer=='learned' else 0)
    require(physical_sum['solver_optimizer']==(8 if distributed else 4)
            and physical_sum['proposer_optimizer']==(4 if distributed else 1)*(proposer=='learned'),
            'physical optimizer applications include every replica')
    # Reconstruct canonical serial journal order and unique-update call addresses.
    events = before_events+[dict(kind='window_start',window=w,solver_state=incoming_hash,
        proposer_state=incoming_p,contexts=window['contexts'],probes=window['probes'],probe_before=before,
        logical_steps=initial_steps)]+[e for m in menus for e in m['events']]
    for branch in range(2):
        for update in range(2):
            rows = [r for r in training if r['branch']==branch and r['update']==update]
            examples = sorted([r for r in rows if r['kind']=='solver_example'],key=lambda r:r['item'])
            steps = [r for r in rows if r['kind']=='solver_step']
            require([r['item'] for r in examples]==list(range(4)) and len(steps)==1,'four examples and one unique solver step')
            events.extend(examples+steps)
        rows = sorted([r for r in after_events if r['branch']==branch],key=lambda r:r['item'])
        events.extend(rows)
        events.append(dict(kind='branch',window=w,branch=branch,probe_before=before,
            probe_after=[r['score'] for r in rows],incoming_state=incoming_hash,
            endpoint_state=state_hash(endpoints[branch]['endpoint']),**results[branch],
            logical_steps=dict(initial_steps,solver=initial_steps['solver']+2)))
    events.extend(actor)
    token = dict(generation=0,solver_sequence=0,solver_backward=0,proposer_sequence=0,proposer_backward=0)
    cumulative = dict(calls_before)
    for row in events:
        kind=row['kind']
        if kind=='conjunction_probe_score':
            cumulative['sequence']+=row['sequence_count']; token['solver_sequence']+=row['sequence_tokens']
        elif kind=='proposal' and row['branch']==0:
            count=2*len(row['menu_task_ids']); cumulative['sequence']+=count;token['proposer_sequence']+=count
        elif kind=='solver_example':
            for k,v in row['calls'].items():cumulative[k]+=v
            token['solver_sequence']+=row['sequence_tokens'];token['solver_backward']+=row['backward_tokens']
        elif kind=='solver_step':
            cumulative['solver_optimizer']+=1;row['calls']=dict(cumulative)
        elif kind=='branch':row['calls']=dict(cumulative)
        elif kind=='proposer_score':
            cumulative['sequence']+=1;cumulative['backward']+=1
            token['proposer_sequence']+=len(row['token_ids']);token['proposer_backward']+=len(row['token_ids'])
    cumulative['proposer_optimizer']+=int(proposer=='learned')
    require(cumulative=={k:calls_before[k]+v for k,v in canonical.items()},'independently reconstructed all-call journal')
    model.calls=dict(cumulative)
    return dict(events=events,calls=canonical,per_rank_calls=per_rank,physical_calls=physical_sum,
        token_exposures=token,utilities=[r['utility'] for r in results],utility_difference=delta,
        menu_sizes=[m['size'] for m in menus],commit_branch=commit,commit_seed=commit_seed,
        proposer_gradient_norm=p_norm,proposer_step=p_step,solver_state=committed_solver,proposer_state=role_hash('proposer'),
        full_states=full_states,logical_steps=dict(model.steps),
        nonzero_solver=sum(int(r['gradient_norm']>0 and r['step']['parameters_changed']) for r in training if r['kind']=='solver_step'),
        nonzero_proposer=int(p_norm is not None and p_norm>0 and p_step['parameters_changed']),
        maximum_replay_residual=max(r.get('maximum_replay_residual',0.) for r in events),
        multivalued_target=objective=='set' and any(len(tasks[a['image_id'],a['task_id']]['answers'])>1 for b in batches for a in b),
        selected_answer_exposures=sum(len(tasks[a['image_id'],a['task_id']]['answers']) for b in batches for a in b))


def run(project, root, index, qualify=False, resume_checkpoint=None, resume_sha256=None):
    if json.loads((Path(root)/'config.json').read_text()).get('study') in (CONJUNCTION_IMPORTANCE_STUDY, CONJUNCTION_REPEAT_STUDY):
        require(not qualify, 'importance study uses CPU qualification and complete scientific fits')
        return run_importance(project,root,index)
    from PIL import Image, ImageOps
    started = time.monotonic()
    project, root = Path(project), Path(root)
    frozen = authenticate(project, root)
    require('src/natural_train.py' in frozen['source'] and 'src/natural_evidence.py' in frozen['source'],
            'worker and witness compiler source pinned')
    require({'config.json', 'bank.json'} <= set(frozen['run']), 'training phase binds complete configuration and bank')
    cfg = json.loads((root / 'config.json').read_text())
    bank = json.loads((root / 'bank.json').read_text())
    scale = cfg.get('study') == CONJUNCTION_SCALE_STUDY
    require(cfg.get('distributed_world_size',1) in (1,4), 'serial or four-rank scale execution')
    distributed_requested = scale and cfg.get('distributed_world_size',1)==4
    distributed = None
    distributed_rank = int(os.environ['RANK']) if distributed_requested else 0
    require(not distributed_requested or (int(os.environ['WORLD_SIZE'])==4 and distributed_rank in range(4)),
            'four explicitly addressed one-visible-GCD processes')
    leader = distributed_rank == 0
    require(scale or (resume_checkpoint is None and resume_sha256 is None), 'resume is restricted to explicit scale checkpoints')
    require(not scale or not qualify, 'scale uses admitted historical prefixes and CPU qualification')
    conjunction = cfg['schema'] == CONJUNCTION_TEACHER_SCHEMA
    horizon = cfg.get('study') == CONJUNCTION_HORIZON_STUDY
    deployment = cfg.get('study') == CONJUNCTION_DEPLOYMENT_STUDY
    deficit = cfg.get('study') == CONJUNCTION_DEFICIT_STUDY or deployment
    packet_mode = cfg['schema']==PACKET_SCHEMA
    family_control = cfg.get('study') == SEMANTIC_FAMILY_CONTROL_STUDY
    semantic_policy = conjunction_teacher_config(cfg) if conjunction else semantic_teacher_config(cfg)
    reward_mode = packet_reward_mode(cfg) if packet_mode else 'all'
    scoped = cfg['schema'] in (SCOPED_SCHEMA,PACKET_SCHEMA)
    confirmation = False if scoped or conjunction else confirmation_config(cfg)
    validate_workers(cfg)
    mode = 'qualify' if qualify else 'pilot'
    if conjunction:
        require(not qualify and 'src/natural_sparse.py' in frozen['source'],
                'actual conjunction fits and complete positive compiler source')
        if scale:
            prepared_scale = prepare_conjunction_scale(root,index)
            images,tasks,base_schedules,settings,selected_receipt = (prepared_scale[k] for k in
                ('images','tasks','schedules','settings','receipt'))
            scale_start = cfg['initial_window']; resume_document = None
            require((resume_checkpoint is None) == (resume_sha256 is None), 'explicit paired resume path and SHA')
            if resume_checkpoint is not None:
                resume_checkpoint = Path(resume_checkpoint)
                require(resume_checkpoint.is_file() and not resume_checkpoint.is_symlink()
                        and resume_checkpoint.resolve().is_relative_to((root/'outputs'/str(index)/'checkpoints').resolve())
                        and sha(resume_checkpoint) == resume_sha256, 'owned literal committed resume checkpoint')
                resume_document = json.loads(resume_checkpoint.with_suffix('.json').read_text())
                require(resume_document['checkpoint_sha256'] == resume_sha256
                        and resume_document['config_sha256'] == sha(root/'config.json')
                        and resume_document['freeze_sha256'] == sha(root/'freeze.json')
                        and resume_document['worker'] == index, 'resume metadata and current immutable study')
                scale_start = resume_document['next_window']
                latest = json.loads((root/'outputs'/str(index)/'progress.json').read_text())
                require(latest['checkpoint_sha256'] == resume_sha256 and latest['next_window'] == scale_start,
                        'resume only the latest published boundary, never silently roll back committed history')
            elif leader:
                require(not (root/'outputs'/str(index)).exists(), 'base prefix begins once; existing attempts require explicit recovery')
            scale_limits = scale_segment(cfg,scale_start)
            schedules = [base_schedules[w%64] for w in range(scale_start,scale_limits['stop_window'])]
            settings = dict(settings,windows=len(schedules),runtime_limit_seconds=scale_limits['runtime_limit_seconds'])
        elif deficit:
            prepared_deficit=(prepare_policy_deployment if deployment else prepare_deficit_curriculum)(root,index)
            images,tasks,schedules,settings,selected_receipt=(prepared_deficit[k] for k in ('images','tasks','schedules','settings','receipt'))
        else:
            images,tasks,schedules,settings,selected_receipt=conjunction_bank(root,bank,cfg)
        image_root = Path(cfg['source_data_root'])
        require(image_root.is_absolute(), 'explicit original collection image root')
        progress_function=conjunction_log_progress
    elif scoped:
        require(not qualify and 'src/scoped_instances.py' in frozen['source'],
                'actual scoped fits only and complete scoped compiler source pin')
        require(cfg['bank_sha256']==sha(root/'bank.json') and
                frozen['run'].get('source_facts.json')==cfg['source_facts_sha256']==sha(root/'source_facts.json'),
                'explicit scoped bank and complete public perception-source pins')
        if family_control:
            prepared_family = prepare_semantic_family_control(root, index)
            images,tasks,schedules,settings,selected_receipt = (prepared_family[k] for k in
                ('images','tasks','schedules','settings','receipt'))
        else:
            images,tasks,schedules,settings,selected_receipt=(packet_bank if packet_mode else scoped_bank)(root,bank,cfg)
        for row in images.values():
            require(frozen['run'].get(row['image_path'])==sha(root/row['image_path']),
                    'every marked training/probe image bound by current freeze')
        from .scoped_instances import (generate_answer as answer_generator,
                                       signed_progress as progress_function)
        if packet_mode:
            progress_function=packet_log_progress
    else:
        images,tasks,schedules,settings,selected_receipt=validate_bank(
            root,bank,cfg,mode,return_selection=True)
        answer_generator=generate_answer
        progress_function=signed_progress
    confirmation_bindings = {}
    if confirmation:
        require('src/natural_data.py' in frozen['source'], 'selected-support replay source pinned')
        if cfg['schema'] == SPARSE_SCHEMA:
            require('src/natural_sparse.py' in frozen['source'], 'raw sparse support replay source pinned')
        confirmation_bindings = dict(
            verification_admission_sha256=validate_confirmation_verification(root, cfg, selected_receipt),
            selected_bank_receipt_sha256=canonical_hash(selected_receipt))
    roster = cfg['phase_workers'][mode]
    require(type(index) is int and 0 <= index < len(roster), 'owned worker index')
    if cfg.get('study') in (SEMANTIC_FULL_CREDIT_STUDY,CONJUNCTION_COVERAGE_STUDY,CONJUNCTION_HORIZON_STUDY,CONJUNCTION_DEFICIT_STUDY,CONJUNCTION_DEPLOYMENT_STUDY):
        require(index in cfg['executed_indices'], 'only released new learned endpoints execute')
    worker = roster[index]
    continuation_source = conjunction_continuation_source(cfg,index) if horizon else None
    objective, proposer, seed = worker['objective'], worker['proposer'], int(worker['seed'])
    require(objective in OBJECTIVES and proposer in PROPOSERS, 'factorial worker cell')
    admission_hash = (conjunction_admission(root,cfg,selected_receipt) if conjunction else
                      (packet_admission if packet_mode else scoped_admission)(root,cfg,selected_receipt) if scoped else
                      None if qualify else validate_pilot_admission(root,cfg))
    if scoped:
        confirmation_bindings=dict(scoped_admission_sha256=admission_hash,
            scoped_bank_receipt_sha256=canonical_hash(selected_receipt),scoped_bank_receipt=selected_receipt,
            target_contract='one_complete_canonical_ID_set',
            reward_semantics='decoded_balanced_per_candidate_accuracy_against_frozen_perception_not_reference_truth')
    if packet_mode:
        confirmation_bindings=dict(packet_admission_sha256=admission_hash,
            packet_bank_receipt_sha256=canonical_hash(selected_receipt),packet_bank_receipt=selected_receipt,
            target_contract='equal_mean_of_four_native_canonical_target_CEs_including_chat_end',
            reward_semantics='original_image_fixed_probe_packet_mean_native_target_logscore_progress',
            teacher_fallibility_preserved=True,geometry_subtraction=False)
        if cfg.get('study') in PACKET_REWARD_STUDIES or semantic_policy:
            confirmation_bindings.update(packet_reward_mode=reward_mode,
                reward_semantics=('original_image_fixed_probe_packet_mean_native_target_logscore_progress'
                    if reward_mode == 'all' else
                    'original_image_fixed_probe_positive_category_mask_native_target_logscore_progress_denominator64'),
                computed_probe_packets=16,computed_probe_questions=64,
                reward_probe_questions=64 if reward_mode == 'all' else 12,
                reward_probe_images=16 if reward_mode == 'all' else 6,
                reward_question_denominator=64,reward_unselected_question_weight=0.,
                reward_selected_question_weight=1./64,
                reward_includes_chat_end_248046=True,reward_selection_uses_answers=False)
        if semantic_policy:
            confirmation_bindings.update(study=cfg['study'],
                proposer_policy='independent_yes_no_v1',
                proposer_score_semantics='single_next_token_yes_no_log_odds',
                proposer_verbalizer_token_ids=[13602,8725],proposer_includes_chat_end=False,
                proposer_temperature=1.,proposer_menu_order='lexicographic_utf8_compact_four_question_json',
                solver_lr=2e-5,proposer_lr=2e-4)
        if family_control:
            family_source = prepared_family['document']['workers'][index // 2]
            confirmation_bindings.update(family_control=cfg['family_control'],
                family_schedule_sha256=cfg['family_schedule_sha256'],
                source_training_admission_sha256=cfg['source_training_admission_sha256'],
                source_training_config_sha256=cfg['source_training_config_sha256'],
                source_learned_worker=family_source['source_learned_worker'],
                source_records_sha256=prepared_family['source_records_sha256'],
                paired_credit_semantics='diagnostic_only_non_iid_family_quotas; zero_proposer_gradients',
                runtime_device_environment={key:os.environ.get(key) for key in (
                    'ROCR_VISIBLE_DEVICES','SLURM_PROCID','SLURM_LOCALID','SLURMD_NODENAME','SLURM_JOB_PARTITION')})
    if conjunction:
        confirmation_bindings=dict(study=cfg['study'],conjunction_admission_sha256=admission_hash,
            conjunction_bank_receipt_sha256=canonical_hash(selected_receipt),
            conjunction_bank_receipt=selected_receipt,
            source_data_root=cfg['source_data_root'],
            source_native_audit_sha256=cfg['source_native_audit_sha256'],
            source_bank_sha256=cfg['source_bank_sha256'],
            target_contract='negative_logsumexp_of_all_unique_canonical_category_chat_end_completions',
            feedback='set_event_logmass',
            reward_semantics='mean_fixed64_question_complete_supported_category_logmass_progress',
            computed_probe_questions=64,reward_probe_questions=64,reward_probe_images=64,
            reward_question_denominator=64,reward_selected_question_weight=1./64,
            reward_includes_chat_end_248046=True,teacher_fallibility_preserved=True,
            geometry_subtraction=False,proposer_policy='independent_yes_no_v1',
            proposer_score_semantics='single_next_token_yes_no_log_odds',
            proposer_verbalizer_token_ids=[13602,8725],proposer_includes_chat_end=False,
            proposer_temperature=1.,proposer_menu_order='lexicographic_utf8_compact_question_json',
            solver_lr=2e-5,proposer_lr=2e-4)
        if cfg['study'] == CONJUNCTION_COVERAGE_STUDY:
            confirmation_bindings.update(probe_profile=cfg['probe_profile'],
                probe_roster_sha256=cfg['probe_roster_sha256'],
                original_training_admission_sha256=CONJUNCTION_ORIGINAL_ADMISSION_SHA,
                reused_original_frozen_controls=True,new_matched_frozen_controls=False)
    if deficit:
        confirmation_bindings.update(feedback=cfg['feedback'],
            reward_semantics='incoming_complete_supported_answer_mass_deficit; not solver_progress',
            computed_probe_questions=0,reward_probe_questions=0,reward_probe_images=0,
            reward_question_denominator=4,reward_selected_question_weight=.25,
            training_admission_sha256=cfg['training_admission_sha256'],
            checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'],
            image_choice_tasks_sha256=cfg['image_choice_tasks_sha256'],parent=prepared_deficit['parent'])
        if deployment:
            confirmation_bindings.update(deployment_arm=worker['deployment_arm'],execution_profile=cfg['execution_profile'],
                reward_semantics='none; frozen proposer deployment without candidate diagnostics or policy updates',
                reward_question_denominator=0,reward_selected_question_weight=0.,
                proposer_parent=prepared_deficit['proposer_parent'],frozen_reference=prepared_deficit['reference'],
                frozen_training_admission_sha256=cfg['frozen_training_admission_sha256'],
                frozen_checkpoint_admission_sha256=cfg['frozen_checkpoint_admission_sha256'],
                p0_training_admission_sha256=cfg['p0_training_admission_sha256'],
                p0_checkpoint_admission_sha256=cfg['p0_checkpoint_admission_sha256'])
        else:confirmation_bindings['deficit_arm']=worker['deficit_arm']
    arm = proposer + '_' + objective
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job.isdigit() and (not conjunction or (job.isascii() and int(job)>0)), 'literal allocated Slurm job')
    worker_output = root / ('qualification' if qualify else 'outputs') / str(index)
    output = worker_output/'segments'/job if scale else worker_output
    if scale and leader:
        import fcntl
        worker_output.mkdir(parents=True,exist_ok=True)
        scale_lock = (worker_output/'worker.lock').open('a')
        fcntl.flock(scale_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    if leader: output.mkdir(parents=True, exist_ok=False)
    if distributed: distributed.barrier()
    model = None
    stream = (output / 'records.jsonl').open('x', buffering=1) if leader else open(os.devnull,'w')
    def emit(kind, **fields):
        if not leader: return
        row = dict(kind=kind, worker=index, arm=arm, seed=seed, objective=objective, proposer=proposer,
                   elapsed_seconds=time.monotonic() - started)
        require(all(row[key] == fields[key] for key in set(row) & set(fields)), 'consistent event identity')
        row.update(fields)
        if deployment:
            row['deployment_arm']=worker['deployment_arm']
            row.setdefault('segment','scientific')
        elif deficit:
            row['deficit_arm']=worker['deficit_arm']
        if horizon and row.get('window') is not None:
            row['local_window'] = row['window'] - cfg['window_offset']
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        if (deficit or scale) and kind=='entry':
            save_json(output/'entry.json',row)
    def live(phase, **fields):
        if not leader and distributed is None: return
        value = dict(phase=phase, elapsed_seconds=time.monotonic() - started, **fields)
        rank_suffix = '' if leader else '_rank_%d'%distributed.rank
        temporary = output / ('live'+rank_suffix+'.tmp')
        temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
        temporary.replace(output / ('live'+rank_suffix+'.json'))
        if scale and leader:
            value.update(worker=index,job_id=job,segment_start_window=scale_start,
                         segment_stop_window=scale_limits['stop_window'])
            temporary = worker_output/'live.tmp'
            temporary.write_text(json.dumps(value,sort_keys=True,allow_nan=False));temporary.replace(worker_output/'live.json')
    def guard():
        require(time.monotonic() - started < settings['runtime_limit_seconds'], 'finite native runtime guard')
    def role_hash(role):
        return state_hash(model.capture_role(role, include_rng=False))
    def open_image(identity):
        with Image.open((image_root if conjunction else root) / images[identity]['image_path']) as opened:
            return ImageOps.exif_transpose(opened).convert('RGB')
    def measure(addresses, stage, window=None, branch=None):
        credits = []
        for item, address in enumerate(addresses):
            guard()
            identity, task_id = address['image_id'], address['task_id']
            task = tasks[identity, task_id]
            live(stage, window=window, branch=branch, item=item)
            if conjunction:
                with open_image(identity) as image:
                    prediction=conjunction_set_score(model,image,task,cfg['score_replay_tolerance'],guard)
                expected_calls['sequence'] += prediction['sequence_count']
                token_exposures['solver_sequence'] += prediction['sequence_tokens']
                credits.append(prediction['score'])
                emit('conjunction_probe_score',stage=stage,window=window,branch=branch,item=item,
                     split=images[identity]['split'],image_id=identity,task_id=task_id,
                     image_rgb_sha256=images[identity]['image_rgb_sha256'],**prediction)
                continue
            if packet_mode:
                with open_image(identity) as image:
                    prediction=packet_score(model,image,task,guard)
                expected_calls['sequence'] += 4
                token_exposures['solver_sequence'] += prediction['sequence_tokens']
                credits.extend(packet_probe_credit(task,prediction,reward_mode))
                emit('packet_probe_score',stage=stage,window=window,branch=branch,item=item,
                     split=images[identity]['split'],image_id=identity,task_id=task_id,
                     image_rgb_sha256=images[identity]['image_rgb_sha256'],**prediction)
                continue
            with open_image(identity) as image:
                prediction = answer_generator(model, image, task, bank['vocabulary'], cfg['max_solver_tokens'])
            if scoped:
                credit=prediction['verified_credit']
                require(type(credit) in (int,float) and math.isfinite(credit) and 0<=credit<=1
                        and type(prediction['supported']) is bool
                        and prediction['exact_correct']==prediction['supported']
                        and type(prediction['format_valid']) is bool,
                        'finite scoped partial credit with separate exact-set and format outcomes')
                credits.append(credit)
            else:
                credits.append(prediction['supported'])
            token_exposures['generation'] += len(prediction['raw']['token_ids'])
            emit('generation', stage=stage, window=window, branch=branch, item=item,
                 split=images[identity]['split'], image_id=identity, task_id=task_id,
                 **prediction,
                 image_rgb_sha256=images[identity]['image_rgb_sha256'])
        if packet_mode:
            require(len(credits) == 16,
                    'all sixteen packet scores retain the fixed sixty-four-question denominator')
        if conjunction:
            require(len(credits) == 64, 'all sixty-four fixed natural-question events')
        return credits
    nonzero_solver = nonzero_proposer = 0
    utilities, differences, menu_sizes = [], [], []
    maximum_residual = 0.
    multivalued_target = False
    parameter_bindings = {}
    window_times = []
    selected_answer_exposures = 0
    expected_calls = dict(generation=0, sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0)
    rank_calls = [dict(expected_calls) for _ in range(4)] if distributed_requested else None
    def distributed_accounting():
        if distributed is None: return {}
        return dict(per_rank_calls=copy.deepcopy(rank_calls),
            physical_calls={k:sum(r[k] for r in rank_calls) for k in expected_calls},
            call_accounting='calls/cumulative_calls count unique algorithm updates; per_rank_calls/physical_calls count every replica optimizer application; sequence/backward totals are physical')
    token_exposures = dict(generation=0, solver_sequence=0, solver_backward=0,
                           proposer_sequence=0, proposer_backward=0)
    try:
        guard()
        live('loading')
        if deficit:
            from .proposer_diagnostic import QuestionSignalModel, restore_question_signal_parent
            model = QuestionSignalModel({**cfg,'initialization_seed':seed})
            restored_deficit=restore_question_signal_parent(model,prepared_deficit['parent'])
            if deployment:
                qualification_result,qualification_pins=qualify_policy_deployment(
                    model,prepared_deficit,root,index,job,emit,live,guard,open_image)
                require(model.calls==qualification_result['calls'],'all physical native qualification calls retained')
                # Only counters reset. The complete inherited S/Adam/RNG and original P0
                # are restored explicitly after the all-worker integrity barrier.
                model.calls={k:0 for k in model.calls}
                restored_deficit=restore_policy_deployment_roles(model,prepared_deficit,restored_deficit['solver'])
                emit('scientific_reset',segment='scientific',qualification_sha256=qualification_pins,
                     qualification_calls=qualification_result['calls'],calls=dict(model.calls),
                     logical_steps=dict(model.steps),full_states={r:state_hash(v) for r,v in restored_deficit.items()},
                     restored_rng_sha256=prepared_deficit['parent']['rng_sha256'])
        else:
            model = Model({**cfg, 'initialization_seed': seed})
        continuation_bindings = (restore_scale_parent(model,prepared_scale) if scale else
                                 restore_conjunction_continuation(model,continuation_source) if horizon else {})
        if scale:
            scale_history = []; last_scale_checkpoint = None
            if resume_checkpoint is not None:
                require(sha(resume_checkpoint) == resume_sha256, 'unchanged resume bytes before tensor load')
                payload = model.torch.load(resume_checkpoint,map_location='cpu',weights_only=False)
                validated = validate_scale_checkpoint(payload,cfg,worker,sha(root/'config.json'),sha(root/'freeze.json'))
                require(validated['next_window'] == scale_start, 'sidecar and tensor boundary agree')
                scale_history = payload['records_chain']
                require(scale_history and scale_history[-1]['stop_window'] == scale_start,
                        'resume contains the complete accepted record chain')
                cursor = cfg['initial_window']
                for segment in scale_history:
                    path = Path(segment['path'])
                    require(path.resolve().is_relative_to(worker_output.resolve())
                            and not path.is_symlink() and segment['start_window'] == cursor
                            and segment['stop_window'] > cursor
                            and scale_file_prefix(path,segment['bytes']) == segment['sha256'],
                            'immutable complete-window native history prefix')
                    cursor = segment['stop_window']
                require(cursor == scale_start, 'no omitted or duplicate committed windows')
                for role in ('solver','proposer'): model.restore_role(payload['roles'][role])
                require(all(state_hash(model.capture_role(r)) == payload['full_states'][r] for r in model.named)
                        and all(v == 0 for v in model.calls.values()), 'exact resumed full roles with fresh physical counters')
                continuation_bindings.update(initial_logical_steps=dict(model.steps),
                    source_calls=payload['cumulative_calls'],source_cumulative_calls=payload['cumulative_calls'],
                    resume_checkpoint_sha256=resume_sha256,resume_checkpoint_path=str(resume_checkpoint))
                last_scale_checkpoint = dict(resume_document)
                del payload
            continuation_bindings.update(scale_start_window=scale_start,scale_stop_window=scale_limits['stop_window'],
                checkpoint_every_windows=cfg['checkpoint_every_windows'],checkpoint_solver_steps=cfg['checkpoint_solver_steps'],
                restored_rng_sha256=state_hash(model.capture_role('solver')['rng']))
        if horizon:
            continuation_bindings['runtime_device_environment'] = {key:os.environ.get(key) for key in (
                'ROCR_VISIBLE_DEVICES','SLURM_PROCID','SLURM_LOCALID','SLURMD_NODENAME','SLURM_JOB_PARTITION')}
        if deficit:
            parent=prepared_deficit['parent']
            continuation_bindings=dict(source_worker=worker['source_worker'],source_checkpoint_sha256=parent['checkpoint_sha256'],
                source_complete_sha256=parent['complete_sha256'],source_records_sha256=parent['records_sha256'],
                source_config_sha256=parent['config_sha256'],source_freeze_sha256=parent['freeze_sha256'],
                source_archive_sha256=parent['source_archive_sha256'],initial_logical_steps=dict(model.steps),
                source_calls=parent['source_calls'],source_cumulative_calls=parent['source_cumulative_calls'],
                restored_rng_sha256=parent['rng_sha256'],initial_full_states={r:state_hash(v) for r,v in restored_deficit.items()},
                new_continuation_fits=True,original_endpoints_reused_as_initial_states=True,
                runtime_device_environment={key:os.environ.get(key) for key in ('ROCR_VISIBLE_DEVICES','SLURM_PROCID',
                    'SLURM_LOCALID','SLURMD_NODENAME','SLURM_JOB_PARTITION')})
            if deployment:
                continuation_bindings.update(new_continuation_fits=False,mixed_role_initialization=True,
                    proposer_source_worker=worker['proposer_source_worker'],
                    proposer_checkpoint_sha256=prepared_deficit['proposer_parent']['checkpoint_sha256'],
                    qualification_sha256=sha(output/'qualification.json'),all_qualification_sha256=qualification_pins,
                    qualification_calls=qualification_result['calls'],qualification_token_exposures=qualification_result['token_exposures'],
                    qualification_windows=17,qualification_logical_steps=qualification_result['logical_steps'])
        if distributed_requested:
            # Large model/cache and parent loads precede the finite collective timeout.
            distributed = ScaleDistributed()
            continuation_bindings.update(distributed_world_size=4,distributed_gradient_reduction='SUM',
                distributed_gradient_backend='nccl',distributed_object_backend='gloo',
                distributed_timeout_seconds=120,distributed_branch_ranks=[[0,1],[2,3]])
        confirmation_bindings.update(continuation_bindings)
        initial_steps = dict(model.steps)
        initial = {role: role_hash(role) for role in model.named}
        if confirmation or scoped or conjunction:
            parameter_bindings['initial_parameter_hashes'] = {
                role: state_hash(dict(model.named[role])) for role in model.named}
        initial_adam_empty = all(not optimizer.state for optimizer in model.optimizers.values())
        require(not initial_adam_empty if horizon or deficit or scale else initial_adam_empty,
                'restored trained Adam state or original empty initialization')
        if family_control:
            require(initial == family_source['initial_roles'] and
                    parameter_bindings['initial_parameter_hashes'] == family_source['initial_parameter_hashes']
                    and state_hash(model.capture_role('solver')) == family_source['initial_solver_full_state_sha256'],
                    'original seed S/P parameters, empty Adam and complete shared RNG identity')
            confirmation_bindings['initial_solver_full_state_sha256'] = family_source['initial_solver_full_state_sha256']
        emit('entry', qualification=qualify, job_id=job, config_sha256=sha(root/'config.json'),
             bank_sha256=sha(root/'bank.json'), freeze_sha256=sha(root/'freeze.json'),
             initial_roles=initial, initial_adam_empty=initial_adam_empty, model=model.spec, settings=settings,
             versions=dict(torch=model.torch.__version__), answer_target_ending=model.answer_target_ending,
             qualification_admission_sha256=admission_hash,
             reference_kl_beta=0., labels_source='frozen_external_perception_only',
             benchmark_references_loaded=False, calls=dict(model.calls),
             **confirmation_bindings, **parameter_bindings)
        loading_seconds = time.monotonic() - started
        if scale:
            def write_scale_checkpoint(next_window):
                nonlocal last_scale_checkpoint
                if distributed and not leader:
                    last_scale_checkpoint = distributed.broadcast(None)
                    return last_scale_checkpoint
                stream.flush(); os.fsync(stream.fileno())
                records = output/'records.jsonl'; record_length = records.stat().st_size
                chain = scale_history + [dict(path=str(records),bytes=record_length,
                    sha256=scale_file_prefix(records,record_length),job_id=job,
                    start_window=scale_start,stop_window=next_window)]
                roles = {r:model.capture_role(r) for r in model.named}
                progress = dict(initial=initial,initial_steps=initial_steps,parameter_bindings=parameter_bindings,
                    expected_calls=dict(expected_calls),token_exposures=dict(token_exposures),
                    nonzero_solver=nonzero_solver,nonzero_proposer=nonzero_proposer,utilities=utilities,
                    differences=differences,menu_sizes=menu_sizes,maximum_residual=maximum_residual,
                    multivalued_target=multivalued_target,window_times=window_times,
                    selected_answer_exposures=selected_answer_exposures)
                payload = dict(schema=cfg['schema'],checkpoint_schema='natural-conjunction-scale-checkpoint-v1',study=cfg['study'],qualification=False,
                    model=model.spec,worker=worker,worker_index=index,job_id=job,roles=roles,
                    proposer_policy=cfg['proposer_policy'],feedback=cfg['feedback'],solver_lr=cfg['solver_lr'],proposer_lr=cfg['proposer_lr'],
                    config_sha256=sha(root/'config.json'),bank_sha256=cfg['bank_sha256'],freeze_sha256=sha(root/'freeze.json'),
                    next_window=next_window,scale_start_window=scale_start,scale_stop_window=scale_limits['stop_window'],
                    checkpoint_boundary='after_commit_and_proposer_step',calls=dict(model.calls),
                    cumulative_calls={k:continuation_bindings['source_calls'][k]+v for k,v in model.calls.items()},
                    parent=dict(continuation_bindings),progress=progress,records_chain=chain,
                    full_states={r:state_hash(v) for r,v in roles.items()},
                    role_states={r:state_hash({k:x for k,x in v.items() if k != 'rng'}) for r,v in roles.items()})
                payload.update(continuation_bindings,final_rng_sha256=state_hash(roles['solver']['rng']))
                payload.update(distributed_accounting())
                payload.update({key:confirmation_bindings[key] for key in (
                    'proposer_score_semantics','proposer_verbalizer_token_ids','proposer_includes_chat_end',
                    'proposer_temperature','proposer_menu_order')})
                validated = validate_scale_checkpoint(payload,cfg,worker,payload['config_sha256'],payload['freeze_sha256'])
                directory = worker_output/'checkpoints';directory.mkdir(exist_ok=True)
                target = directory/('window_%06d.pt'%next_window)
                require(not target.exists() and not target.with_suffix('.json').exists(), 'immutable checkpoint published once')
                temporary = target.with_suffix('.tmp');require(not temporary.exists(),'no abandoned checkpoint replacement')
                model.torch.save(payload,temporary)
                with temporary.open('rb') as checkpoint_file: os.fsync(checkpoint_file.fileno())
                temporary.replace(target)
                document = dict(schema='natural-conjunction-scale-progress-v1',study=cfg['study'],worker=index,job_id=job,
                    next_window=next_window,logical_steps=validated['logical_steps'],checkpoint_path=str(target),
                    checkpoint_sha256=sha(target),config_sha256=payload['config_sha256'],freeze_sha256=payload['freeze_sha256'],
                    segment_start_window=scale_start,segment_stop_window=scale_limits['stop_window'],
                    source_checkpoint_sha256=worker['source_checkpoint_sha256'],
                    status='COMPLETE' if next_window==2500 else 'COMMITTED_CHECKPOINT',
                    full_states=validated['full_states'],calls=dict(model.calls),cumulative_calls=payload['cumulative_calls'],
                    records_chain=chain)
                save_json(target.with_suffix('.json'),document)
                temporary = worker_output/'progress.tmp';temporary.write_text(json.dumps(document,sort_keys=True,allow_nan=False))
                temporary.replace(worker_output/'progress.json'); last_scale_checkpoint = document
                if distributed: distributed.broadcast(document)
                return document
            completed_scale_windows = 0
            scale_stop_reason = 'FIXED_SEGMENT_END'
        for local_window_index, window in enumerate(schedules):
            stop_for_time = scale and time.monotonic()-started >= settings['runtime_limit_seconds']-600
            if distributed: stop_for_time = distributed.broadcast(stop_for_time)
            if stop_for_time:
                require(completed_scale_windows > 0, 'no scientific window fit inside this allocation')
                scale_stop_reason = 'FINITE_RUNTIME_CHECKPOINT';break
            window_index = local_window_index + (scale_start if scale else cfg['window_offset'] if horizon else 0)
            guard()
            window_started = time.monotonic()
            if distributed:
                result = collect_scale_window(model,prepared_scale,window,window_index,open_image,guard,live,distributed)
                for event in result['events']:
                    event=dict(event);kind=event.pop('kind');emit(kind,**event)
                for key,value in result['calls'].items(): expected_calls[key]+=value
                for key,value in result['token_exposures'].items():token_exposures[key]+=value
                for target,increment in zip(rank_calls,result['per_rank_calls']):
                    for key,value in increment.items():target[key]+=value
                utilities.extend(result['utilities']);differences.append(result['utility_difference'])
                menu_sizes.extend(result['menu_sizes']);nonzero_solver+=result['nonzero_solver']
                nonzero_proposer+=result['nonzero_proposer'];selected_answer_exposures+=result['selected_answer_exposures']
                multivalued_target |= result['multivalued_target']
                maximum_residual=max(maximum_residual,result['maximum_replay_residual'])
                require(model.calls==expected_calls,'canonical distributed window accounting')
                window_times.append(time.monotonic()-window_started)
                emit('window_complete',window=window_index,
                    **{k:result[k] for k in ('utility_difference','commit_branch','commit_seed',
                       'proposer_gradient_norm','proposer_step','solver_state','proposer_state','logical_steps')},
                    paired_coefficient_sum_per_context=0.,actual_coefficient_sum_per_context=0.,
                    calls=dict(model.calls),expected_calls=dict(expected_calls),token_exposures=dict(token_exposures),
                    window_seconds=window_times[-1],**distributed_accounting())
                completed_scale_windows+=1;next_window=window_index+1
                if next_window%cfg['checkpoint_every_windows']==0 or 2*next_window in cfg['checkpoint_solver_steps'] \
                        or next_window==scale_limits['stop_window']:
                    write_scale_checkpoint(next_window)
                if local_window_index==0:
                    emit('conjunction_first_window',estimated_total_seconds=loading_seconds+window_times[0]*len(schedules),
                        runtime_guarantee=False,hard_guard_seconds=settings['runtime_limit_seconds'],
                        committed_solver_parameter_changed=(state_hash(dict(model.named['solver'])) !=
                            parameter_bindings['initial_parameter_hashes']['solver']),
                        no_discard_or_restart=True,calls=dict(model.calls))
                continue
            if deficit:
                result=collect_deficit_window(model,prepared_deficit,window,emit,live,guard,open_image)
                for key,n in result['calls'].items():expected_calls[key]+=n
                for key,n in result['token_exposures'].items():token_exposures[key]+=n
                nonzero_solver+=result['nonzero_solver'];nonzero_proposer+=result['nonzero_proposer']
                selected_answer_exposures+=result['selected_answer_exposures']
                maximum_residual=max(maximum_residual,result['maximum_replay_residual'])
                menu_sizes.extend([4]*4)
                utilities.extend(r['expected_deficit_change'] for r in result['post_policy'])
                differences.extend(r['total_variation'] for r in result['post_policy'])
                multivalued_target |= any(len(tasks[a['image_id'],a['task_id']]['answers'])>1 for a in result['actions'])
                window_times.append(time.monotonic()-window_started)
                require(model.calls==expected_calls,'cumulative deficit call accounting')
                emit('window_complete',window=window_index,window_seconds=window_times[-1],
                     expected_calls=dict(expected_calls),calls=dict(model.calls),
                     cumulative_token_exposures=dict(token_exposures),
                     **{k:v for k,v in result.items() if k!='calls'})
                if local_window_index==0:
                    emit('deployment_first_window' if deployment else 'deficit_first_window',
                         estimated_total_seconds=loading_seconds+window_times[0]*64,
                         runtime_guarantee=False,hard_guard_seconds=settings['runtime_limit_seconds'],
                         no_discard_or_restart=True,calls=dict(model.calls))
                continue
            incoming = model.capture_role('solver')
            incoming_hash = state_hash(incoming)
            incoming_p = role_hash('proposer')
            before = measure(window['probes'], 'probe_before', window_index)
            emit('window_start', window=window_index, solver_state=incoming_hash,
                 proposer_state=incoming_p, contexts=window['contexts'], probes=window['probes'],
                 probe_before=before, logical_steps=dict(model.steps))
            family_assignments = []
            if family_control:
                for branch, quota in enumerate(family_source['windows'][window_index]['branches']):
                    assignment = semantic_family_assignment(window['contexts'], tasks, quota['family_counts'],
                                                            seed, window_index, branch)
                    family_assignments.append(assignment)
                    emit('family_assignment', window=window_index, branch=branch, **assignment)
            batches = [[], []]
            for item, context in enumerate(window['contexts']):
                guard()
                identity = context['image_id']
                candidates = [tasks[identity, task_id] for task_id in context['task_ids']]
                if semantic_policy:
                    candidates = (conjunction_candidates if conjunction else semantic_candidates)(candidates)
                    menu_ids = [p['task_id'] if conjunction else p['packet_id'] for p in candidates]
                    with open_image(identity) as image:
                        candidate_prompts,completions,menu_lp,scores = semantic_candidate_scores(
                            model,image,candidates,guard,
                            conjunction_candidate_prompt if conjunction else semantic_candidate_prompt)
                    prompt = None  # Every score uses only its own candidate prompt.
                    semantic_fields = dict(proposer_policy='independent_yes_no_v1',
                        menu_score_semantics='single_next_token_yes_no_log_odds',
                        source_menu_task_ids=context['task_ids'],candidate_prompts=candidate_prompts,
                        candidate_prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in candidate_prompts],
                        canonical_question_json=[(conjunction_question_json if conjunction else
                                                  semantic_question_json)(p) for p in candidates],
                        verbalizer_token_ids=[13602,8725],verbalizer_signs=[1.,-1.])
                else:
                    menu_ids = context['task_ids']
                    prompt = packet_menu_prompt(candidates) if packet_mode else menu_prompt(candidates)
                    completions = [model.target_ids(str(i + 1)) for i in range(len(candidates))]
                    require(len({tuple(x) for x in completions}) == len(completions), 'unique finite-menu completion events')
                    with open_image(identity) as image:
                        menu_lp = []
                        for target in completions:
                            guard()
                            menu_lp.append(_score(model, image, prompt, target, 'proposer'))
                    scores = [math.fsum(row) for row in menu_lp]
                    semantic_fields = {}
                logz = logsumexp(scores)
                probabilities = [math.exp(x - logz) for x in scores]
                menu_sizes.append(len(candidates))
                expected_calls['sequence'] += len(candidates) * (2 if semantic_policy else 1)
                token_exposures['proposer_sequence'] += (2*len(candidates) if semantic_policy else sum(map(len, completions)))
                for branch in range(2):
                    branch_probabilities = probabilities
                    branch_logz = logz
                    family_fields = {}
                    if family_control:
                        assigned = family_assignments[branch]['assigned_families'][item]
                        allowed = [j for j, p in enumerate(candidates) if p['family'] == assigned]
                        branch_logz = logsumexp([scores[j] for j in allowed])
                        branch_probabilities = [math.exp(s - branch_logz) if j in allowed else 0.
                                                for j, s in enumerate(scores)]
                        family_fields = dict(assigned_family=assigned, eligible_indices=allowed,
                            unconditional_probabilities=probabilities,
                            family_assignment_sha256=canonical_hash(family_assignments[branch]),
                            selection_semantics='initial_semantic_softmax_conditioned_on_assigned_family')
                    draw_seed = address_seed(seed, 'natural-teaching', mode, 'proposal', window_index, item, branch)
                    threshold = random.Random(draw_seed).random()
                    cumulative = 0.
                    selected = allowed[-1] if family_control else len(candidates) - 1
                    for k, probability in enumerate(branch_probabilities):
                        cumulative += probability
                        if threshold < cumulative:
                            selected = k
                            break
                    target_seed = address_seed(seed, 'natural-teaching', mode, 'target', window_index, item, branch)
                    selected_answer = (0 if packet_mode else
                        random.Random(target_seed).randrange(len(candidates[selected]['answers'])))
                    selected_prompt = candidate_prompts[selected] if semantic_policy else prompt
                    action = dict(image_id=identity, task_id=menu_ids[selected],
                                  selected_index=selected, token_ids=completions[selected],
                                  token_logprobs=menu_lp[selected], prompt=selected_prompt,
                                  answer_index=selected_answer, target_seed=target_seed)
                    batches[branch].append(action)
                    if conjunction:
                        selected_answer_exposures += len(candidates[selected]['answers'])
                    emit('proposal', window=window_index, branch=branch, item=item,
                         image_id=identity, family=context['family'], menu_task_ids=menu_ids,
                         menu_token_ids=completions, menu_token_logprobs=menu_lp, menu_summed_scores=scores,
                         menu_answer_counts=([1]*len(candidates) if packet_mode else [len(task['answers']) for task in candidates]),
                         **(dict(menu_question_counts=[4]*len(candidates),target_interpretation='four_singleton_targets_per_packet')
                            if packet_mode else {}),
                         probabilities=branch_probabilities, draw_seed=draw_seed, draw_uniform=threshold,
                         selected_task_id=action['task_id'], selected_index=selected,
                         selected_log_probability=scores[selected]-branch_logz, selected_answer_index=selected_answer,
                         target_seed=target_seed, prompt=selected_prompt,
                         prompt_sha256=hashlib.sha256(selected_prompt.encode()).hexdigest(),
                         **semantic_fields, **family_fields,
                         image_rgb_sha256=images[identity]['image_rgb_sha256'])
            require(role_hash('proposer') == incoming_p, 'proposal scoring preserves P')
            require(role_hash('solver') == state_hash({k: v for k, v in incoming.items() if k != 'rng'}),
                    'proposal scoring preserves solver and Adam')
            branches = []
            for branch, actions in enumerate(batches):
                model.restore_role(incoming)
                for update in range(settings['updates_per_window']):
                    model.activate('solver')
                    model.model.zero_grad(set_to_none=True)
                    for item, action in enumerate(actions):
                        guard()
                        live('solver_backward', window=window_index, branch=branch, update=update, item=item)
                        task = tasks[action['image_id'], action['task_id']]
                        with open_image(action['image_id']) as image:
                            if packet_mode:
                                info=backward_packet(model,image,task,1./len(actions),cfg['score_replay_tolerance'],guard)
                            else:
                                info = backward_answers(model, image, task, objective, action['answer_index'],
                                                        1. / len(actions), cfg['score_replay_tolerance'], guard)
                        maximum_residual = max(maximum_residual, info['maximum_replay_residual'])
                        expected_calls['sequence'] += info['calls']['sequence']
                        expected_calls['backward'] += info['calls']['backward']
                        token_exposures['solver_sequence'] += info['sequence_tokens']
                        token_exposures['solver_backward'] += info['backward_tokens']
                        multivalued_target |= not packet_mode and objective == 'set' and len(task['answers']) > 1
                        emit('solver_example', window=window_index, branch=branch, update=update, item=item,
                             image_id=action['image_id'], task_id=action['task_id'],
                             **(dict(packet_id=task['packet_id']) if packet_mode else dict(question=task['question'])),
                             image_rgb_sha256=images[action['image_id']]['image_rgb_sha256'], **info)
                    norm = model.step('solver')
                    expected_calls['solver_optimizer'] += 1
                    nonzero_solver += int(norm > 0 and model.last_step['parameters_changed'])
                    emit('solver_step', window=window_index, branch=branch, update=update,
                         gradient_norm=norm, step=dict(model.last_step), calls=dict(model.calls))
                require(role_hash('proposer') == incoming_p, 'solver learning preserves P')
                after = measure(window['probes'], 'probe_after', window_index, branch)
                result = progress_function(before, after)
                endpoint = model.capture_role('solver')
                branches.append(dict(endpoint=endpoint, actions=actions, result=result))
                utilities.append(result['utility'])
                emit('branch', window=window_index, branch=branch, probe_before=before, probe_after=after,
                     incoming_state=incoming_hash, endpoint_state=state_hash(endpoint), **result,
                     logical_steps=dict(model.steps), calls=dict(model.calls))
            delta = branches[0]['result']['utility'] - branches[1]['result']['utility']
            differences.append(delta)
            commit_seed = address_seed(seed, 'natural-teaching', mode, 'independent_commit', window_index)
            commit = commit_seed % 2
            model.restore_role(branches[commit]['endpoint'])
            committed_solver = role_hash('solver')
            model.activate('proposer')
            model.model.zero_grad(set_to_none=True)
            # The two iid branches share every menu/context. Their coefficients
            # sum to zero at each context, cancelling the conditional normalizer.
            # Frozen P performs the same hypothetical backwards, then discards.
            for branch, actions in enumerate(batches):
                # Family-matched branches need not be iid; no hypothetical policy
                # gradient is claimed. Retain only matched zero-weight P work.
                paired_coefficient = 0. if family_control else (-.5 if branch == 0 else .5) * delta
                coefficient = paired_coefficient if proposer == 'learned' else 0.
                for item, action in enumerate(actions):
                    guard()
                    replay_rows = ([(action['token_ids'][j], action['token_logprobs'][j], sign, name)
                                    for j,sign,name in ((0,1.,'YES'),(1,-1.,'NO'))]
                                   if semantic_policy else
                                   [(action['token_ids'],action['token_logprobs'],1.,None)])
                    for target, recorded, sign, verbalizer in replay_rows:
                        with open_image(action['image_id']) as image:
                            lp = model.sequence_logps(image, action['prompt'], target,
                                                     role='proposer', grad=True)
                            values = lp.detach().cpu().double().tolist()
                            require(len(values) == len(recorded), 'complete proposer replay token population')
                            residual = max(abs(a-b) for a, b in zip(values, recorded))
                            require(residual <= cfg['score_replay_tolerance'], 'unchanged proposer score replay')
                            maximum_residual = max(maximum_residual, residual)
                            loss = coefficient * sign * lp.double().sum()
                            loss_value = float(loss.detach())
                            loss.backward()
                            del loss, lp
                            model.finish_backward()
                        expected_calls['sequence'] += 1
                        expected_calls['backward'] += 1
                        token_exposures['proposer_sequence'] += len(target)
                        token_exposures['proposer_backward'] += len(target)
                        emit('proposer_score', window=window_index, branch=branch, item=item,
                             image_id=action['image_id'], task_id=action['task_id'],
                             coefficient=coefficient*sign, paired_coefficient=paired_coefficient*sign,
                             token_ids=target, token_logprobs=values,
                             **(dict(verbalizer=verbalizer,verbalizer_sign=sign,
                                     action_coefficient=coefficient,
                                     action_paired_coefficient=paired_coefficient,
                                     proposer_policy='independent_yes_no_v1',
                                     prompt_sha256=hashlib.sha256(action['prompt'].encode()).hexdigest())
                                if semantic_policy else {}),
                             loss=loss_value, hypothetical=proposer == 'frozen', maximum_replay_residual=residual)
            p_step = p_norm = None
            if proposer == 'learned':
                p_norm = model.step('proposer')
                expected_calls['proposer_optimizer'] += 1
                p_step = dict(model.last_step)
                nonzero_proposer += int(p_norm > 0 and p_step['parameters_changed'])
            else:
                model.model.zero_grad(set_to_none=True)
                require(role_hash('proposer') == incoming_p, 'frozen proposer and Adam unchanged')
            require(role_hash('solver') == committed_solver and state_hash(incoming) == incoming_hash,
                    'P update preserves committed S and incoming transaction')
            expected_calls['generation'] += 0 if packet_mode or conjunction else 3 * len(window['probes'])
            require(model.calls == expected_calls, 'complete independent physical-call accounting')
            window_times.append(time.monotonic() - window_started)
            emit('window_complete', window=window_index, utility_difference=delta, commit_branch=commit,
                 commit_seed=commit_seed, proposer_gradient_norm=p_norm, proposer_step=p_step,
                 solver_state=committed_solver, proposer_state=role_hash('proposer'),
                 paired_coefficient_sum_per_context=0., actual_coefficient_sum_per_context=0.,
                 logical_steps=dict(model.steps), calls=dict(model.calls), expected_calls=dict(expected_calls),
                 token_exposures=dict(token_exposures), window_seconds=window_times[-1])
            if scale:
                completed_scale_windows += 1
                next_window = window_index+1
                if next_window%cfg['checkpoint_every_windows'] == 0 or 2*next_window in cfg['checkpoint_solver_steps'] \
                        or next_window == scale_limits['stop_window']:
                    write_scale_checkpoint(next_window)
            if (scoped or conjunction) and local_window_index==0:
                emit('conjunction_first_window' if conjunction else 'scoped_first_window',
                    estimated_total_seconds=loading_seconds+window_times[0]*len(schedules),
                    runtime_guarantee=False,hard_guard_seconds=settings['runtime_limit_seconds'],
                    committed_solver_parameter_changed=(state_hash(dict(model.named['solver']))!=
                        parameter_bindings['initial_parameter_hashes']['solver']),
                    no_discard_or_restart=True,calls=dict(model.calls))
        windows, updates = (completed_scale_windows if scale else len(schedules)), settings['updates_per_window']
        if scale:
            next_window = scale_start+windows
            if last_scale_checkpoint is None or last_scale_checkpoint['next_window'] != next_window:
                write_scale_checkpoint(next_window)
        require(model.steps == dict(solver=initial_steps['solver']+windows*updates,
                    proposer=initial_steps['proposer']+(windows if proposer == 'learned' else 0)),
                'exact committed role horizon')
        require(model.calls['solver_optimizer'] == (1 if deficit else 2)*windows*updates and
                model.calls['proposer_optimizer'] == model.steps['proposer']-initial_steps['proposer'],
                'exact physical optimizer horizon')
        require(nonzero_solver > 0, 'actual solver parameter learning')
        expected_generations = 0 if packet_mode or conjunction else 3 * windows * settings['probe_size']
        require(model.calls['generation'] == expected_generations, 'all immutable probe and evaluation generations')
        if proposer == 'frozen':
            require(role_hash('proposer') == initial['proposer'], 'full frozen-P identity')
        end_roles = {role: role_hash(role) for role in model.named}
        if confirmation or scoped or conjunction:
            parameter_bindings['final_parameter_hashes'] = {
                role: state_hash(dict(model.named[role])) for role in model.named}
            parameter_bindings['committed_parameter_changes'] = {
                role: parameter_bindings['initial_parameter_hashes'][role] !=
                      parameter_bindings['final_parameter_hashes'][role] for role in model.named}
        admission = dict(reward_variation=any(x != 0 for x in differences),
                         some_positive_supported_progress=any(x > 0 for x in utilities),
                         nontrivial_menu=any(x > 1 for x in menu_sizes),
                         actual_proposer_update=nonzero_proposer > 0)
        if scoped:
            admission.update(committed_solver_change=parameter_bindings['committed_parameter_changes']['solver'],
                committed_proposer_change=parameter_bindings['committed_parameter_changes']['proposer'],
                scoped_learning_mechanism_exercised=(parameter_bindings['committed_parameter_changes']['solver'] and
                    (proposer=='frozen' or (admission['reward_variation'] and admission['actual_proposer_update'] and
                     parameter_bindings['committed_parameter_changes']['proposer']))),
                flat_reward_is_reported_not_retried=True,downstream_efficacy_established=False,
                some_positive_partial_credit_progress=any(x>0 for x in utilities))
            del admission['some_positive_supported_progress']
        if packet_mode:
            admission['packet_learning_mechanism_exercised']=admission.pop('scoped_learning_mechanism_exercised')
            admission['some_positive_target_logscore_progress']=admission.pop('some_positive_partial_credit_progress')
            admission['downstream_efficacy_established']=False
            menu_calls=sum(menu_sizes)
            require(model.calls==dict(generation=0,
                sequence=5376+2*menu_calls if semantic_policy else 5248+menu_calls,
                backward=1280 if semantic_policy else 1152,
                solver_optimizer=64,proposer_optimizer=16 if proposer=='learned' else 0),
                'complete 16-window packet scores/backwards including all four questions')
        if conjunction:
            admission.update(committed_solver_change=parameter_bindings['committed_parameter_changes']['solver'],
                committed_proposer_change=parameter_bindings['committed_parameter_changes']['proposer'],
                conjunction_learning_mechanism_exercised=(parameter_bindings['committed_parameter_changes']['solver']
                    and (proposer=='frozen' or (admission['reward_variation'] and admission['actual_proposer_update']
                        and parameter_bindings['committed_parameter_changes']['proposer']))),
                flat_reward_is_reported_not_retried=True,downstream_efficacy_established=False,
                some_positive_set_logmass_progress=admission.pop('some_positive_supported_progress'))
            if deficit:
                admission['some_positive_expected_deficit_change']=admission.pop('some_positive_set_logmass_progress')
                admission['deficit_learning_mechanism_exercised']=admission.pop('conjunction_learning_mechanism_exercised')
                all_answers=sum(len(tasks[c['image_id'],t]['answers']) for w in schedules for c in w['contexts'] for t in c['task_ids'])
                require(all_answers==1148 and model.calls==dict(generation=0,
                    sequence=4*selected_answer_exposures+(2048 if deployment else all_answers+6144),
                    backward=2*selected_answer_exposures+(0 if deployment else 2048),solver_optimizer=128,
                    proposer_optimizer=64 if proposer=='learned' else 0), 'exact complete deficit fit accounting')
                if deployment:
                    admission['policy_deployment_exercised']=admission.pop('deficit_learning_mechanism_exercised')
                    admission.pop('some_positive_expected_deficit_change')
            probe_answers=sum(len(tasks[p['image_id'],p['task_id']]['answers'])
                              for p in schedules[0]['probes'])
            require(deficit or model.calls == dict(generation=0,
                sequence=3*windows*probe_answers+2*updates*selected_answer_exposures
                         +2*sum(menu_sizes)+4*settings['batch_size']*windows,
                backward=updates*selected_answer_exposures+4*settings['batch_size']*windows,
                solver_optimizer=2*windows*updates,proposer_optimizer=windows if proposer=='learned' else 0),
                'complete variable-answer conjunction target, probe and verbalizer accounting')
        qualified = (admission['reward_variation'] and admission['actual_proposer_update']
                     and (objective != 'set' or multivalued_target)
                     and (not confirmation or (admission['some_positive_supported_progress'] and
                          all(parameter_bindings['committed_parameter_changes'].values()))))
        qualification_status = ('QUALIFIED' if qualified else 'NOT_QUALIFIED') if qualify else 'NOT_APPLICABLE'
        if conjunction:
            require((prepare_conjunction_scale(root,index)['receipt'] if scale else
                     (prepare_policy_deployment if deployment else prepare_deficit_curriculum)(root,index)['receipt'] if deficit else conjunction_bank(root,bank,cfg)[-1]) == selected_receipt,
                    'external source bank, compiler and selected pixels unchanged through training')
            guard()
        continuation_accounting = (dict(new_run_calls=dict(model.calls),cumulative_calls={
            key:continuation_bindings['source_cumulative_calls' if deficit else 'source_calls'][key]+value for key,value in model.calls.items()},
            final_rng_sha256=state_hash(model.capture_role('solver')['rng'])) if horizon or deficit or scale else {})
        continuation_accounting.update(distributed_accounting())
        if deployment:
            continuation_accounting.pop('cumulative_calls')
            continuation_accounting.update(physical_calls={k:model.calls[k]+qualification_result['calls'][k] for k in model.calls},
                physical_token_exposures={k:token_exposures[k]+qualification_result['token_exposures'][k] for k in token_exposures},
                mixed_role_accounting='source_calls/source_cumulative_calls retain the whole H checkpoint history as provenance, '
                    'not composite P0 history; P0 has its separate literal role source and no inherited H proposer counter; '
                    'physical_calls counts this allocation including qualification')
        emit('finished', calls=dict(model.calls), logical_steps=dict(model.steps), final_roles=end_roles,
             admission=admission, qualification_status=qualification_status,
             maximum_replay_residual=maximum_residual, token_exposures=dict(token_exposures),
             set_arm_multivalued_target_exercised=multivalued_target,
             **parameter_bindings, **continuation_accounting)
        stream.close()
        if distributed and not leader:
            distributed.barrier()
            return
        checkpoint = dict(schema=cfg['schema'], qualification=qualify, model=model.spec,
                          roles={role: model.capture_role(role) for role in model.named},
                          config_sha256=sha(root/'config.json'), bank_sha256=sha(root/'bank.json'),
                          freeze_sha256=sha(root/'freeze.json'), job_id=job, calls=dict(model.calls))
        if semantic_policy:
            checkpoint.update({key:confirmation_bindings[key] for key in (
                'study','proposer_policy','feedback' if conjunction else 'packet_reward_mode','solver_lr','proposer_lr',
                'proposer_score_semantics','proposer_verbalizer_token_ids','proposer_includes_chat_end',
                'proposer_temperature','proposer_menu_order')})
        if family_control:
            checkpoint.update({key:confirmation_bindings[key] for key in (
                'family_control','family_schedule_sha256','source_training_admission_sha256',
                'source_training_config_sha256','source_learned_worker','source_records_sha256',
                'paired_credit_semantics','initial_solver_full_state_sha256')})
        if conjunction and cfg['study'] == CONJUNCTION_COVERAGE_STUDY:
            checkpoint.update({key:confirmation_bindings[key] for key in (
                'probe_profile','probe_roster_sha256','original_training_admission_sha256',
                'reused_original_frozen_controls','new_matched_frozen_controls')})
        if horizon or deficit or scale:
            checkpoint.update(continuation_bindings,**continuation_accounting)
        if deficit:
            checkpoint.update(parent=prepared_deficit['parent'],
                training_admission_sha256=cfg['training_admission_sha256'],checkpoint_admission_sha256=cfg['checkpoint_admission_sha256'])
            if deployment:
                checkpoint.update(deployment_arm=worker['deployment_arm'],execution_profile=cfg['execution_profile'],
                    proposer_parent=prepared_deficit['proposer_parent'])
            else:checkpoint['deficit_arm']=worker['deficit_arm']
        if scale:
            # The published resume capsule is the literal segment endpoint, not a
            # second serialization with a different identity.
            os.link(last_scale_checkpoint['checkpoint_path'],output/'checkpoint.pt')
        else:
            model.torch.save(checkpoint, output/'checkpoint.pt')
        authenticate(project, root)
        receipt = dict(schema=cfg['schema'], status='COMPLETE', implementation_pass=True,
                       worker=index, arm=arm, seed=seed, objective=objective, proposer=proposer,
                       qualification=qualify, job_id=job, config_sha256=sha(root/'config.json'),
                       bank_sha256=sha(root/'bank.json'), freeze_sha256=sha(root/'freeze.json'),
                       records_sha256=sha(output/'records.jsonl'), checkpoint_sha256=sha(output/'checkpoint.pt'),
                       initial_roles=initial, final_roles=end_roles, calls=dict(model.calls),
                       logical_steps=dict(model.steps), settings=settings, admission=admission,
                       qualification_status=qualification_status,
                       qualification_admission_sha256=admission_hash,
                       nonzero_updates=dict(solver=nonzero_solver, proposer=nonzero_proposer),
                       token_exposures=dict(token_exposures), set_arm_multivalued_target_exercised=multivalued_target,
                       utilities=utilities, utility_differences=differences, menu_sizes=menu_sizes,
                       maximum_replay_residual=maximum_residual, benchmark_references_loaded=False,
                       loading_seconds=loading_seconds, window_seconds=window_times,
                       estimated_pilot_training_seconds=loading_seconds + max(window_times) * (windows if conjunction else 16),
                       seconds=time.monotonic()-started, **confirmation_bindings, **parameter_bindings,
                       **continuation_accounting)
        if deficit:
            receipt['entry_sha256']=sha(output/'entry.json')
            receipt['selected_answer_exposures']=selected_answer_exposures
        if scale:
            receipt.update(segment_schema='natural-conjunction-scale-segment-v1',status='SEGMENT_COMPLETE',
                study_complete=next_window == 2500,segment_complete=True,stop_reason=scale_stop_reason,
                next_window=next_window,completed_windows=windows,entry_sha256=sha(output/'entry.json'),
                selected_answer_exposures=selected_answer_exposures,checkpoint_path=last_scale_checkpoint['checkpoint_path'],
                resume_sidecar_sha256=sha(Path(last_scale_checkpoint['checkpoint_path']).with_suffix('.json')),
                records_chain=last_scale_checkpoint['records_chain'])
        save_json(output/'complete.json', receipt)
        live('complete', admission=admission,**(dict(next_window=next_window,study_complete=next_window==2500) if scale else {}))
        if distributed: distributed.barrier()
    except BaseException as error:
        if not stream.closed:
            stream.close()
        failure_name = 'failure.json' if leader else 'failure_rank_%d.json'%distributed_rank
        save_json(output/failure_name, dict(worker=index, arm=arm, seed=seed, job_id=job,
                  error=type(error).__name__+': '+str(error), traceback=traceback.format_exc(),
                  calls=dict(model.calls) if model else None, seconds=time.monotonic()-started,
                  config_sha256=sha(root/'config.json'), freeze_sha256=sha(root/'freeze.json')))
        raise
    finally:
        if scale and leader: scale_lock.close()
        if distributed: distributed.close()


def self_checks():
    """CPU autograd checks of set loss and paired conditional-policy gradient."""
    import torch
    for objective in OBJECTIVES:
        scores = torch.tensor([-3.2, -1.1, -5.4], dtype=torch.float64, requires_grad=True)
        for selected in range(3):
            loss = -scores[selected] if objective == 'single' else -torch.logsumexp(scores, 0)
            gradient, = torch.autograd.grad(loss, scores, retain_graph=True)
            value, derivative = objective_coefficients(scores.detach().tolist(), objective, selected)
            require(abs(value-float(loss.detach())) < 1e-12 and
                    torch.allclose(gradient, torch.tensor(derivative, dtype=torch.float64), atol=1e-12, rtol=0),
                    'independent objective derivative')
    scores = torch.tensor([-2., -4., -3.], dtype=torch.float64, requires_grad=True)
    coefficient = .125
    complete = coefficient * ((scores[2]-torch.logsumexp(scores, 0)) -
                              (scores[0]-torch.logsumexp(scores, 0)))
    reduced = coefficient * (scores[2]-scores[0])
    first, = torch.autograd.grad(complete, scores, retain_graph=True)
    second, = torch.autograd.grad(reduced, scores)
    require(torch.equal(first, second), 'paired common-menu conditional normalizer cancels')
    require(signed_progress([False, True, False], [True, False, False]) ==
            dict(utility=0., repairs=1, regressions=1, denominator=3, before=1, after=1),
            'regressions retain the fixed denominator')
    require(canonical_answer(dict(text=' cat\n', terminated=True), ['cat']) == 'cat'
            and canonical_answer(dict(text='Cat.', terminated=True), ['cat']) == 'cat'
            and canonical_answer(dict(text='FIRE\tHYDRANT.', terminated=True), ['fire hydrant']) == 'fire hydrant'
            and canonical_answer(dict(text='cat..', terminated=True), ['cat']) is None
            and canonical_answer(dict(text='a cat', terminated=True), ['cat']) is None
            and canonical_answer(dict(text='cat', terminated=False), ['cat']) is None,
            'frozen canonical case/space/single-period normalization, no semantic guessing')
    require(objective_coefficients([-10000., -10001.], 'set', 0)[0] > 9999., 'stable small probabilities')
    class TinyScorer:
        target_eos_id = 248046
        def __init__(self):
            self.weight = torch.nn.Parameter(torch.tensor([.12, -.23], dtype=torch.float64))
            self.graph_live = False
            self.calls = dict(generation=0, sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0)
        def target_ids(self, answer):
            return [ord(char) for char in answer] + [self.target_eos_id]
        def values(self, target):
            matrix = torch.tensor([[1.+(token % 7)/10., (i+1)/10.]
                                   for i, token in enumerate(target)], dtype=torch.float64)
            return -torch.nn.functional.softplus(matrix @ self.weight) - 2.
        def sequence_logps(self, image, prompt, ids, role='solver', grad=False):
            require(not self.graph_live and role == 'solver', 'bounded single-role CPU replay graph')
            with torch.set_grad_enabled(grad):
                values = self.values(ids)
            self.graph_live = grad
            self.calls['sequence'] += 1
            return values
        def finish_backward(self):
            require(self.graph_live, 'one completed CPU backward graph')
            self.graph_live = False
            self.calls['backward'] += 1
    matched_calls = []
    for objective in OBJECTIVES:
        fake = TinyScorer()
        task = dict(question='Name one visible category.', answers=['cat', 'fire hydrant', 'dog'])
        direct_scores = torch.stack([fake.values(fake.target_ids(a)).sum() for a in task['answers']])
        direct = (-direct_scores[1] if objective == 'single' else -torch.logsumexp(direct_scores, 0)) * .25
        reference, = torch.autograd.grad(direct, fake.weight)
        result = backward_answers(fake, None, task, objective, 1, .25, 1e-12, lambda: None)
        require(torch.allclose(fake.weight.grad, reference, atol=1e-12, rtol=1e-12),
                'sequential native-style VJP equals independent full-graph objective')
        require(not fake.graph_live and result['maximum_replay_residual'] == 0., 'every replay graph released')
        matched_calls.append(fake.calls)
    require(matched_calls[0] == matched_calls[1] ==
            dict(generation=0, sequence=6, backward=3, solver_optimizer=0, proposer_optimizer=0),
            'single/set targets have exactly matched physical scoring and backward calls')
    # Ephemeral CPU receipts exercise the native release boundary. These are not
    # model runs and are deleted with the temporary directory.
    import tempfile
    import copy
    admission_rejections = 0
    with tempfile.TemporaryDirectory(prefix='natural-admission-') as name:
        root = Path(name)
        cfg = dict(phase_workers=dict(qualify=[dict(objective=o, proposer='learned', seed=2026091903)
                                             for o in OBJECTIVES]))
        for filename, value in (('config', cfg), ('bank', {}), ('freeze', {}), ('verification_readout', {})):
            save_json(root/(filename+'.json'), value)
        base = dict(status='PASS', verification_gate_passed=True,
                    **{name+'_sha256': sha(root/(name+'.json')) for name in ('config', 'bank', 'freeze')},
                    verification_readout_path='verification_readout.json',
                    verification_readout_sha256=sha(root/'verification_readout.json'), qualifications=[])
        receipts = []
        for index, objective in enumerate(OBJECTIVES):
            directory = root/'qualification'/str(index)
            directory.mkdir(parents=True)
            (directory/'records.jsonl').write_text('{}\n')
            (directory/'checkpoint.pt').write_bytes(b'cpu-test-only')
            receipt = dict(status='COMPLETE', implementation_pass=True, qualification=True,
                           qualification_status='QUALIFIED', job_id='123', objective=objective,
                           proposer='learned', seed=2026091903,
                           records_sha256=sha(directory/'records.jsonl'), checkpoint_sha256=sha(directory/'checkpoint.pt'),
                           **{name+'_sha256': base[name+'_sha256'] for name in ('config', 'bank', 'freeze')},
                           nonzero_updates=dict(solver=16, proposer=1), utility_differences=[.0625, 0.],
                           set_arm_multivalued_target_exercised=objective == 'set',
                           logical_steps=dict(solver=8, proposer=2),
                           calls=dict(solver_optimizer=16, proposer_optimizer=2))
            receipts.append(receipt)
        def write_fixture(admission_change=None, receipt_change=None,
                          admission_name='qualification_admission.json'):
            admission = copy.deepcopy(base)
            for index, original in enumerate(receipts):
                receipt = copy.deepcopy(original)
                if index == 0 and receipt_change:
                    receipt_change(receipt)
                directory = root/'qualification'/str(index)
                (directory/'complete.json').write_text(json.dumps(receipt, sort_keys=True))
                admission['qualifications'].append(dict(worker=index, complete_sha256=sha(directory/'complete.json'),
                    records_sha256=sha(directory/'records.jsonl'), job_id='123'))
            if admission_change:
                admission_change(admission)
            (root/admission_name).write_text(json.dumps(admission, sort_keys=True))
        write_fixture()
        require(validate_pilot_admission(root, cfg) == sha(root/'qualification_admission.json'),
                'fully authenticated CPU qualification is admitted')
        failures = [
            (lambda a: a.update(status='FAIL'), None),
            (lambda a: a.update(verification_gate_passed=False), None),
            (lambda a: a.update(bank_sha256='0'*64), None),
            (lambda a: a.update(qualifications=a['qualifications'][:1]), None),
            (lambda a: a.update(verification_readout_path='../outside.json'), None),
            (None, lambda r: r.update(job_id='456')),
            (None, lambda r: r.update(qualification_status='NOT_QUALIFIED')),
            (None, lambda r: r.update(utility_differences=[0., 0.])),
            (None, lambda r: r.update(nonzero_updates=dict(solver=0, proposer=1))),
            (None, lambda r: r.update(nonzero_updates=dict(solver=16, proposer=0))),
            (None, lambda r: r.update(logical_steps=dict(solver=7, proposer=2))),
            (None, lambda r: r.update(checkpoint_sha256='0'*64)),
        ]
        for admission_change, receipt_change in failures:
            write_fixture(admission_change, receipt_change)
            try:
                validate_pilot_admission(root, cfg)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('failed or unbound qualification was admitted')
        # The new study cannot inherit either the old release or a flat-reward
        # native receipt. No detector labels or native model are used here.
        cfg = dict(schema=CONFIRMATION_SCHEMA, phase_workers=dict(
            qualify=[dict(objective='set', proposer='learned', seed=s) for s in CONFIRMATION_SEEDS],
            pilot=[dict(objective='set', proposer=p, seed=s)
                   for p in PROPOSERS for s in CONFIRMATION_SEEDS]))
        validate_workers(cfg)
        for change in (lambda c: c['phase_workers']['qualify'][0].update(seed=2026091903),
                       lambda c: c['phase_workers']['pilot'][0].update(objective='single'),
                       lambda c: c['phase_workers']['pilot'].pop()):
            bad = copy.deepcopy(cfg)
            change(bad)
            try:
                validate_workers(bad)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('changed confirmation roster admitted')
        (root/'config.json').write_text(json.dumps(cfg, sort_keys=True))
        save_json(root/'complementarity_readout.json', {})
        selected_receipt = dict(schema='cpu-selected-support-fixture', status='PASS')
        verification = dict(schema='natural-confirmation-verification-admission-v1',
            status='PASS', verification_gate_passed=True, fresh_complementarity_passed=True,
            data_usability_passed=True, selected_bank_receipt_sha256=canonical_hash(selected_receipt),
            **{name+'_sha256': sha(root/(name+'.json')) for name in ('config', 'bank', 'freeze')},
            **{name+'_readout_'+suffix: (name+'_readout.json' if suffix == 'path' else
                                       sha(root/(name+'_readout.json')))
               for name in ('verification', 'complementarity') for suffix in ('path', 'sha256')})
        def save_verification(value):
            (root/'verification_admission.json').write_text(json.dumps(value, sort_keys=True))
        save_verification(verification)
        require(validate_confirmation_verification(root, cfg, selected_receipt) ==
                sha(root/'verification_admission.json'), 'independent confirmation aggregates admitted')
        for key in ('verification_gate_passed', 'fresh_complementarity_passed', 'data_usability_passed'):
            save_verification({**verification, key: False})
            try:
                validate_confirmation_verification(root, cfg, selected_receipt)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('failed independent confirmation gate admitted')
        save_verification(verification)
        base.update(schema='natural-confirmation-training-admission-v1',
                    config_sha256=sha(root/'config.json'),
                    verification_admission_sha256=sha(root/'verification_admission.json'))
        for index, receipt in enumerate(receipts):
            receipt.update(schema=CONFIRMATION_SCHEMA, objective='set', seed=CONFIRMATION_SEEDS[index],
                           config_sha256=base['config_sha256'], set_arm_multivalued_target_exercised=True,
                           verification_admission_sha256=base['verification_admission_sha256'],
                           utilities=[1/32, 0., 0., 0.],
                           admission=dict(some_positive_supported_progress=True),
                           initial_parameter_hashes=dict(solver='a'*64, proposer='b'*64),
                           final_parameter_hashes=dict(solver='c'*64, proposer='d'*64),
                           committed_parameter_changes=dict(solver=True, proposer=True))
        write_fixture(admission_name='confirmation_admission.json')
        require(validate_pilot_admission(root, cfg) == sha(root/'confirmation_admission.json'),
                'separate two-seed set-only confirmation admitted')
        for admission_change, receipt_change in (
                (lambda a: a.update(schema='old-study'), None),
                (None, lambda r: r.update(utilities=[0., 0., 0., 0.])),
                (None, lambda r: r.update(seed=2026091903)),
                (None, lambda r: r.update(verification_admission_sha256='0'*64)),
                (None, lambda r: r['final_parameter_hashes'].update(solver='a'*64)),
                (None, lambda r: r['committed_parameter_changes'].update(proposer=False)),
                (None, lambda r: r.update(admission=dict(some_positive_supported_progress=False)))):
            write_fixture(admission_change, receipt_change, 'confirmation_admission.json')
            try:
                validate_pilot_admission(root, cfg)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('failed confirmation native qualification admitted')
        # Sparse evidence is a distinct development study. It must not inherit
        # an old comparison pass or skip either seed's committed-parameter gate.
        cfg['schema'] = SPARSE_SCHEMA
        validate_workers(cfg)
        (root/'config.json').write_text(json.dumps(cfg, sort_keys=True))
        sparse_verification = {**verification,
            'schema': 'natural-sparse-evidence-admission-v1',
            'status': 'PASS_DEVELOPMENT_PREREQUISITES',
            'prior_comparison_gate_passed': False,
            'sparse_precision_observation_bound': True,
            'source_specific_complementarity_passed': True,
            'config_sha256': sha(root/'config.json')}
        sparse_verification.pop('verification_gate_passed')
        sparse_verification.pop('fresh_complementarity_passed')
        save_verification(sparse_verification)
        require(validate_confirmation_verification(root, cfg, selected_receipt) ==
                sha(root/'verification_admission.json'), 'separate sparse aggregate evidence admitted')
        for change in (dict(prior_comparison_gate_passed=True),
                       dict(sparse_precision_observation_bound=False),
                       dict(source_specific_complementarity_passed=False),
                       dict(data_usability_passed=False),
                       dict(schema='natural-confirmation-verification-admission-v1')):
            save_verification({**sparse_verification, **change})
            try:
                validate_confirmation_verification(root, cfg, selected_receipt)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('failed or misrepresented sparse prerequisites admitted')
        save_verification(sparse_verification)
        base.update(schema='natural-sparse-training-admission-v1',
                    sparse_development_prerequisites_passed=True, prior_comparison_gate_passed=False,
                    config_sha256=sha(root/'config.json'),
                    verification_admission_sha256=sha(root/'verification_admission.json'))
        base.pop('verification_gate_passed')
        for receipt in receipts:
            receipt.update(schema=SPARSE_SCHEMA, config_sha256=base['config_sha256'],
                           verification_admission_sha256=base['verification_admission_sha256'])
        write_fixture(admission_name='sparse_admission.json')
        require(validate_pilot_admission(root, cfg) == sha(root/'sparse_admission.json'),
                'sparse release retains both strong native qualification checks')
        for admission_change, receipt_change in (
                (lambda a: a.update(sparse_development_prerequisites_passed=False), None),
                (lambda a: a.update(prior_comparison_gate_passed=True), None),
                (lambda a: a.update(schema='natural-confirmation-training-admission-v1'), None),
                (None, lambda r: r.update(schema=CONFIRMATION_SCHEMA)),
                (None, lambda r: r.update(utilities=[0., 0., 0., 0.])),
                (None, lambda r: r.update(utility_differences=[0., 0.])),
                (None, lambda r: r['final_parameter_hashes'].update(solver='a'*64)),
                (None, lambda r: r['committed_parameter_changes'].update(proposer=False))):
            write_fixture(admission_change, receipt_change, 'sparse_admission.json')
            try:
                validate_pilot_admission(root, cfg)
            except RuntimeError:
                admission_rejections += 1
            else:
                raise AssertionError('failed sparse native qualification admitted')
    return dict(status='PASS', objective_derivatives=True, conditional_normalizer_cancellation=True,
                signed_fixed_denominator=True, canonical_parser=True, sequential_gradient_replay=True,
                matched_target_exposures=True, admission_negative_fixtures=admission_rejections,
                separate_confirmation_release=True,
                separate_sparse_release=True,
                native_model_loaded=False)


def scoped_progress_inputs(root, cfg):
    """Bind one previously executed window; no new action/probe selection."""
    from PIL import Image
    from .scoped_instances import render_marked
    root = Path(root)
    require(cfg['schema'] == 'scoped-progress-diagnostic-v1'
            and cfg['initialization_seed'] == 2026091906 and cfg['source_worker'] == 0
            and cfg['source_window'] == 0 and cfg['baseline_score_passes'] == 2
            and cfg['runtime_limit_seconds'] == 1150, 'fixed unrepeated-choice diagnostic')
    source = Path(cfg['source_data_root'])
    names = ('config.json', 'bank.json', 'freeze.json', 'outputs/0/records.jsonl',
             'outputs/0/complete.json', 'training_admission.json')
    require(set(cfg['source_bindings']) == set(names), 'complete prior-window source bindings')
    for name in names:
        require(sha(source/name) == cfg['source_bindings'][name], 'prior source bytes: '+name)
    prior = json.loads((source/'config.json').read_text())
    bank = json.loads((source/'bank.json').read_text())
    complete = json.loads((source/'outputs/0/complete.json').read_text())
    admission = json.loads((source/'training_admission.json').read_text())
    require(prior['schema'] == SCOPED_SCHEMA and prior['phase_workers']['pilot'][0] ==
            dict(objective='set', proposer='frozen', seed=2026091906), 'original seed1906 frozen-P fit')
    for key in ('model', 'max_pixels', 'max_solver_tokens', 'answer_target_ending',
                'solver_lr', 'proposer_lr', 'score_replay_tolerance', 'reference_kl_beta'):
        require(cfg[key] == prior[key], 'unchanged model/target/training setting: '+key)
    require(admission['status'] == 'PASS' and admission['implementation_pass'] is True
            and admission['complete_workers'] == 4 and admission['references_loaded'] is False,
            'all complete original fits independently admitted')
    require(complete['status'] == 'COMPLETE' and complete['worker'] == 0
            and complete['seed'] == 2026091906 and complete['records_sha256'] ==
            cfg['source_bindings']['outputs/0/records.jsonl'], 'literal completed source worker')
    for name in ('config', 'bank', 'freeze'):
        require(complete[name+'_sha256'] == cfg['source_bindings'][name+'.json'], 'source receipt closure')
    images, tasks, schedules, _, bank_receipt = scoped_bank(source, bank, prior)
    records = [json.loads(line) for line in (source/'outputs/0/records.jsonl').read_text().splitlines()]
    entry = records[0]
    require(entry['kind'] == 'entry' and entry['seed'] == 2026091906
            and entry['worker'] == 0 and entry['initial_adam_empty'] is True
            and entry['scoped_bank_receipt_sha256'] == canonical_hash(bank_receipt), 'original initial state')
    window = schedules[0]
    starts = [r for r in records if r['kind'] == 'window_start' and r['window'] == 0]
    require(len(starts) == 1 and starts[0]['contexts'] == window['contexts']
            and starts[0]['probes'] == window['probes'], 'original fixed first window')
    actions = [[r for r in records if r['kind'] == 'proposal' and r['window'] == 0
                and r['branch'] == b] for b in range(2)]
    for branch in range(2):
        require(len(actions[branch]) == 4, 'exact recorded four-action batch')
        for item, action in enumerate(actions[branch]):
            context = window['contexts'][item]
            require(action['item'] == item and action['image_id'] == context['image_id']
                    and action['menu_task_ids'] == context['task_ids']
                    and action['selected_task_id'] == context['task_ids'][action['selected_index']]
                    and action['selected_answer_index'] == 0, 'literal action identity and target')
    expected_generations = {(r['stage'], r['branch'], r['item']): r for r in records
                            if r['kind'] == 'generation' and r['window'] == 0}
    steps = {(r['branch'], r['update']): r for r in records
             if r['kind'] == 'solver_step' and r['window'] == 0}
    expected_examples = {(r['branch'], r['update'], r['item']): r for r in records
                         if r['kind'] == 'solver_example' and r['window'] == 0}
    require(len(expected_generations) == 48 and len(steps) == 8 and len(expected_examples) == 32,
            'complete source native window, no favorable row subset')
    geometry_path = root/'geometry_manifest.json'
    require(sha(geometry_path) == cfg['geometry_manifest_sha256'], 'frozen complete geometry images')
    geometry = json.loads(geometry_path.read_text())
    require(geometry['schema'] == 'scoped-progress-geometry-v1'
            and geometry['background_rgb'] == [128, 128, 128]
            and geometry['source_bank_sha256'] == cfg['source_bindings']['bank.json']
            and geometry['source_records_sha256'] == cfg['source_bindings']['outputs/0/records.jsonl']
            and [r['image_id'] for r in geometry['images']] == [p['image_id'] for p in window['probes']],
            'sixteen ordered geometry controls on the same public training-side probes')
    for row in geometry['images']:
        relative = Path(row['image_path'])
        require(not relative.is_absolute() and '..' not in relative.parts, 'relative frozen geometry PNG')
        original = images[row['image_id']]
        require(sha(root/relative) == row['image_sha256'] and row['image_size'] == original['image_size'],
                'exact geometry file and original size')
        with Image.new('RGB', tuple(original['image_size']), (128,128,128)) as blank:
            expected, _ = render_marked(blank, original['selected_candidates'])
        with Image.open(root/relative) as opened:
            require(opened.mode == 'RGB' and list(opened.size) == row['image_size']
                    and opened.tobytes() == expected.tobytes()
                    and hashlib.sha256(opened.tobytes()).hexdigest() == row['image_rgb_sha256'],
                    'geometry has identical markers with only photographic pixels removed')
        expected.close()
    return dict(source=source, images=images, tasks=tasks, window=window, actions=actions,
                entry=entry, incoming=starts[0], generations=expected_generations, steps=steps,
                examples=expected_examples, geometry={r['image_id']:r for r in geometry['images']},
                bank_receipt=bank_receipt, vocabulary=bank['vocabulary'])


def run_scoped_progress_diagnostic(project, root):
    """Conditional signal assay, never a proposer fit or continuation checkpoint."""
    from PIL import Image
    from .scoped_instances import generate_answer as scoped_generate, signed_progress as scoped_progress
    started = time.monotonic(); project, root = Path(project), Path(root)
    frozen = authenticate(project, root); cfg = json.loads((root/'config.json').read_text())
    require({'src/natural_train.py','src/scoped_instances.py','src/verified_train.py'} <= set(frozen['source'])
            and {'config.json','geometry_manifest.json'} <= set(frozen['run']), 'new diagnostic source/input freeze')
    data = scoped_progress_inputs(root, cfg)
    release_path = root/'diagnostic_admission.json'; release = json.loads(release_path.read_text())
    require(release['schema'] == 'scoped-progress-diagnostic-admission-v1' and release['status'] == 'RELEASED'
            and release['prior_evaluation_complete'] is True and release['diagnostic_only'] is True
            and release['previous_failed_gates_preserved'] is True and release['no_learning_release'] is True
            and release['references_loaded'] is False, 'separate explicit diagnostic release after full evaluation')
    require(release['config_sha256'] == sha(root/'config.json') and release['freeze_sha256'] == sha(root/'freeze.json')
            and release['source_training_admission_sha256'] == cfg['source_bindings']['training_admission.json'],
            'release binds complete current and original admitted inputs')
    require(sha(Path(release['prior_evaluation_admission_path'])) == release['prior_evaluation_admission_sha256'],
            'completed endpoint admission bytes, no reference payload')
    for row in data['geometry'].values():
        require(frozen['run'].get(row['image_path']) == row['image_sha256'], 'geometry PNG in input freeze')
    job = os.environ.get('SLURM_JOB_ID',''); require(job.isdigit(), 'allocated owned diagnostic job')
    out = root/'outputs'/'0'; out.mkdir(parents=True,exist_ok=False)
    stream = (out/'records.jsonl').open('x',buffering=1); model = None
    binding = dict(schema=cfg['schema'],job_id=job,seed=2026091906,source_worker=0,source_window=0,
        config_sha256=sha(root/'config.json'),freeze_sha256=sha(root/'freeze.json'),
        admission_sha256=sha(release_path),source_bindings=cfg['source_bindings'],diagnostic_only=True,references_loaded=False)
    def emit(kind,**fields):
        stream.write(json.dumps(dict(kind=kind,elapsed_seconds=time.monotonic()-started,**fields),
                                sort_keys=True,allow_nan=False)+'\n')
    def guard():
        require(time.monotonic()-started < cfg['runtime_limit_seconds'], 'fixed diagnostic wall guard')
    def roles():
        return {r:state_hash(model.capture_role(r,include_rng=False)) for r in ('solver','proposer')}
    def open_image(identity,view='original'):
        row = data['images'][identity] if view == 'original' else data['geometry'][identity]
        base = data['source'] if view == 'original' else root
        require(sha(base/row['image_path']) == row['image_sha256'], 'literal scored/trained image bytes')
        with Image.open(base/row['image_path']) as opened:
            image = opened.convert('RGB')
        require(list(image.size) == row['image_size']
                and hashlib.sha256(image.tobytes()).hexdigest() == row['image_rgb_sha256'],
                'literal native decoded image pixels')
        return image
    def score_probes(stage,branch=None,repeat=0):
        scores = {}
        for view in ('original','geometry'):
            for item,address in enumerate(data['window']['probes']):
                guard(); task=data['tasks'][address['image_id'],address['task_id']]
                ids=model.target_ids(task['answers'][0]); require(ids[-1] == 248046, 'unaltered chat-end event')
                with open_image(address['image_id'],view) as image:
                    lp=_score(model,image,solver_prompt(task['question']),ids,'solver')
                row=dict(stage=stage,branch=branch,repeat=repeat,item=item,view=view,**address,
                    question=task['question'],answer=task['answers'][0],target_token_ids=ids,token_logprobs=lp,
                    content_logp=math.fsum(lp[:-1]),chat_end_logp=lp[-1],summed_logp=math.fsum(lp),
                    image_rgb_sha256=(data['images'] if view=='original' else data['geometry'])[address['image_id']]['image_rgb_sha256'])
                emit('probe_score',**row);scores[view,item]=row
        return scores
    def decode_probes(stage,branch=None):
        values=[]
        for item,address in enumerate(data['window']['probes']):
            guard(); task=data['tasks'][address['image_id'],address['task_id']]
            with open_image(address['image_id']) as image:
                prediction=scoped_generate(model,image,task,data['vocabulary'],64)
            emit('generation',stage=stage,branch=branch,item=item,**address,**prediction,
                 image_rgb_sha256=data['images'][address['image_id']]['image_rgb_sha256'])
            previous=data['generations'][stage,branch,item]
            require(all(prediction['raw'][k]==previous['raw'][k] for k in ('text','token_ids','terminated'))
                    and prediction['verified_credit']==previous['verified_credit'], 'literal original-window decode replay')
            values.append(prediction['verified_credit'])
        return values
    try:
        guard(); model=Model(cfg); guard()
        require(model.target_eos_id == 248046 and model.eos == [248044]
                and all(not x.state for x in model.optimizers.values()), 'native target event and empty initial Adam')
        incoming=model.capture_role('solver');initial_roles=roles()
        initial_parameters={r:state_hash(dict(model.named[r])) for r in model.named}
        require(initial_roles==data['entry']['initial_roles']
                and initial_parameters==data['entry']['initial_parameter_hashes']
                and state_hash(incoming)==data['incoming']['solver_state'], 'same original initial S/Adam/RNG and P')
        emit('entry',**binding,initial_roles=initial_roles,initial_parameter_hashes=initial_parameters,
             initial_solver_rng_state=state_hash(incoming),calls=dict(model.calls))
        before=decode_probes('probe_before');baseline=score_probes('before')
        baseline_repeat=score_probes('before',repeat=1)
        replay={part:max(abs(baseline[k][part]-baseline_repeat[k][part]) for k in baseline)
                for part in ('content_logp','chat_end_logp','summed_logp')}
        replay['maximum_token_residual']=max(abs(a-b) for k in baseline for a,b in
            zip(baseline[k]['token_logprobs'],baseline_repeat[k]['token_logprobs']))
        emit('baseline_score_replay',residuals=replay,calls=dict(model.calls),same_state=roles()==initial_roles,
             no_scientific_threshold_or_adaptive_repetition=True)
        require(roles()==initial_roles and state_hash(model.capture_role('solver'))==state_hash(incoming),
                'read-only baseline measurements preserve full incoming state')
        branch_scores=[]; decoded=[];maximum_training_residual=0.
        for branch,actions in enumerate(data['actions']):
            model.restore_role(incoming);emit('branch_start',branch=branch,incoming_state=state_hash(model.capture_role('solver')))
            for update in range(4):
                model.activate('solver');model.model.zero_grad(set_to_none=True)
                for item,action in enumerate(actions):
                    guard();task=data['tasks'][action['image_id'],action['selected_task_id']]
                    with open_image(action['image_id']) as image:
                        info=backward_answers(model,image,task,'set',0,.25,cfg['score_replay_tolerance'],guard)
                    emit('solver_example',branch=branch,update=update,item=item,image_id=action['image_id'],
                         task_id=action['selected_task_id'],**info)
                    previous=data['examples'][branch,update,item]
                    require(info['target_token_ids']==previous['target_token_ids']
                            and max(abs(a-b) for a,b in zip(info['token_logprobs'][0],previous['token_logprobs'][0]))
                                <= cfg['score_replay_tolerance'], 'same original training targets and numeric score replay')
                    maximum_training_residual=max(maximum_training_residual,info['maximum_replay_residual'])
                norm=model.step('solver');emit('solver_step',branch=branch,update=update,
                    gradient_norm=norm,step=dict(model.last_step),calls=dict(model.calls))
                require(model.last_step==data['steps'][branch,update]['step'], 'exact original shadow parameter trajectory')
            after=decode_probes('probe_after',branch);decoded.append(scoped_progress(before,after))
            branch_scores.append(score_probes('after',branch));emit('branch_complete',branch=branch,
                decoded_progress=decoded[-1],solver_parameter_sha256=state_hash(dict(model.named['solver'])),calls=dict(model.calls))
            require(roles()['proposer']==initial_roles['proposer'], 'no P activity during shadow replay')
        contrasts={}
        for part in ('content_logp','chat_end_logp','summed_logp'):
            gains={view:[math.fsum(branch_scores[b][view,i][part]-baseline[view,i][part] for i in range(16))/16
                         for b in range(2)] for view in ('original','geometry')}
            contrasts[part]=dict(branch_gains=gains,paired_original=gains['original'][0]-gains['original'][1],
                paired_geometry=gains['geometry'][0]-gains['geometry'][1],
                paired_image_interaction=(gains['original'][0]-gains['original'][1])-(gains['geometry'][0]-gains['geometry'][1]))
        model.restore_role(incoming)
        require(roles()==initial_roles and model.steps==dict(solver=0,proposer=0)
                and state_hash(model.capture_role('solver'))==state_hash(incoming), 'restore original S/Adam/RNG; no committed continuation')
        expected=dict(generation=48,sequence=192,backward=32,solver_optimizer=8,proposer_optimizer=0)
        require(model.calls==expected,'fixed complete diagnostic call population')
        emit('finished',calls=dict(model.calls),logical_steps=dict(model.steps),restored_roles=roles(),
             contrasts=contrasts,decoded_progress=decoded,baseline_score_replay=replay,
             maximum_training_replay_residual=maximum_training_residual,no_checkpoint_or_training_release=True)
        stream.close();authenticate(project,root);guard()
        for name,digest in cfg['source_bindings'].items():
            require(sha(data['source']/name) == digest, 'prior source bindings remain unchanged')
        save_json(out/'complete.json',binding | dict(status='COMPLETE',records_sha256=sha(out/'records.jsonl'),
            calls=expected,logical_steps=dict(model.steps),restored_roles=roles(),baseline_score_replay=replay,
            contrasts=contrasts,decoded_progress=decoded,no_checkpoint_or_training_release=True,
            seconds=time.monotonic()-started))
    except BaseException as error:
        if not stream.closed:stream.close()
        save_json(out/'failure.json',binding | dict(error=type(error).__name__+': '+str(error),
            traceback=traceback.format_exc(),calls=None if model is None else dict(model.calls),
            records_sha256=sha(out/'records.jsonl'),seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, nargs='?')
    parser.add_argument('run', type=Path, nargs='?')
    parser.add_argument('--index', type=int)
    parser.add_argument('--qualify', action='store_true')
    parser.add_argument('--scoped-progress-diagnostic', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--path-mappings', type=Path)
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--resume-sha256')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_checks(), sort_keys=True))
    elif args.prepare_only:
        require(args.project is not None and args.run is not None and args.index is not None and not args.qualify, 'actual preparation only')
        authenticate(args.project,args.run)
        mappings=json.loads(args.path_mappings.read_text()) if args.path_mappings else None
        cfg=json.loads((args.run/'config.json').read_text())
        prepared=(prepare_conjunction_scale if cfg.get('study') == CONJUNCTION_SCALE_STUDY
                  else prepare_importance if cfg.get('study') in (CONJUNCTION_IMPORTANCE_STUDY, CONJUNCTION_REPEAT_STUDY)
                  else prepare_semantic_family_control if cfg.get('study') == SEMANTIC_FAMILY_CONTROL_STUDY
                  else prepare_deficit_curriculum)(args.run,args.index,mappings)
        print(json.dumps(dict(receipt=prepared['receipt'],parent=prepared.get('parent'),worker=args.index),sort_keys=True))
    elif args.scoped_progress_diagnostic:
        require(args.project is not None and args.run is not None and not args.qualify
                and args.index is None, 'single separately released diagnostic mode')
        run_scoped_progress_diagnostic(args.project, args.run)
    else:
        require(args.project is not None and args.run is not None and args.index is not None,
                'project, run, and worker index required')
        run(args.project, args.run, args.index, args.qualify,args.resume_checkpoint,args.resume_sha256)
