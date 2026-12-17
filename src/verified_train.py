"""Question/test pilot: exact constructed targets and paired proposer progress.

Single active training implementation; no imports from archived experiments.
The native loader/LoRA geometry and literal completion alignment were reviewed
against qwen35_9b_runtime_v1/runtime.py and newer_model_canary_v1/run.py in the
legacy archive. The old objectives, donors and controllers are not imported.
Benchmark answers never enter this worker. It generates its own task scenes.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace


# Only these separately released packet studies may use the matched higher P rate.
PACKET_REWARD_STUDIES = {
    'scoped-packet-reward-all-20260920-001': 'all',
    'scoped-packet-reward-category-positive-20260920-001': 'category_positive',
}
SEMANTIC_TEACHER_STUDY = 'scoped-packet-semantic-teacher-20260920-001'
SEMANTIC_FULL_CREDIT_STUDY = 'scoped-packet-semantic-full-credit-20260920-001'
SEMANTIC_FAMILY_CONTROL_STUDY = 'scoped-packet-semantic-family-control-20260921-001'
CONJUNCTION_TEACHER_STUDY = 'natural-conjunction-teaching-20260920-001'
CONJUNCTION_TEACHER_SCHEMA = 'natural-conjunction-teaching-v1'
CONJUNCTION_COVERAGE_STUDY = 'natural-conjunction-probe-coverage-20260920-001'
CONJUNCTION_DEFICIT_STUDY = 'natural-deficit-curriculum-20260921-001'
CONJUNCTION_DEPLOYMENT_STUDY = 'natural-policy-deployment-20260921-001'
CONJUNCTION_HORIZON_STUDY = 'natural-conjunction-horizon-20260920-001'
CONJUNCTION_IMPORTANCE_STUDY = 'natural-importance-proposer-20260921-001'
CONJUNCTION_REPEAT_STUDY = 'natural-uniform-repeat-batch-20260922-001'
CONJUNCTION_SCALE_STUDY = 'natural-conjunction-scale-20260922-001'
CONJUNCTION_ORIGINAL_BANK_SHA = 'bba4741c865bd8204e9b19fd05419ce3a70b36c83b99d2fb240aac9027299cd7'
CONJUNCTION_ORIGINAL_ADMISSION_SHA = 'b3a64a19134cf4e1c0ee354559b734e02da320a64b480c66379c8e3c9bed261f'


def conjunction_teacher_config(cfg):
    """One positive natural-answer study; no historical schema or rate changes."""
    if cfg.get('study') == CONJUNCTION_SCALE_STUDY:
        require(cfg.get('schema') == CONJUNCTION_TEACHER_SCHEMA
                and cfg.get('proposer_policy') == 'independent_yes_no_v1'
                and cfg.get('feedback') == 'set_event_logmass'
                and cfg.get('answer_target_ending') == 'chat_end'
                and cfg.get('solver_lr') == 2e-5 and cfg.get('proposer_lr') == 2e-4
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('total_committed_solver_steps') == 5000
                and cfg.get('initial_window') == 128 and cfg.get('max_segment_windows') == 1250
                and cfg.get('checkpoint_every_windows') == 8
                and cfg.get('checkpoint_solver_steps') == [500, 1000, 2500, 5000]
                and cfg.get('schedule_replay') == 'repeat_original_64_global_addresses'
                and cfg.get('executed_indices') == list(range(6))
                and cfg.get('distributed_world_size',1) in (1,4)
                and type(cfg.get('runtime_limit_seconds')) is int
                and 3600 <= cfg['runtime_limit_seconds'] <= 172680
                and cfg.get('max_solver_tokens') == 64 and cfg.get('max_pixels') == 635904
                and cfg.get('score_replay_tolerance') == 1e-5,
                'fixed 5000 committed-step paired-progress study and finite resumable segments')
        return True
    if cfg.get('study') in (CONJUNCTION_IMPORTANCE_STUDY, CONJUNCTION_REPEAT_STUDY):
        repeat = cfg['study'] == CONJUNCTION_REPEAT_STUDY
        require(cfg.get('schema') == CONJUNCTION_TEACHER_SCHEMA
                and cfg.get('proposer_policy') == 'independent_yes_no_v1'
                and cfg.get('feedback') == ('none_uniform_repeat_batch' if repeat else 'importance_gradient_second_moment')
                and cfg.get('answer_target_ending') == 'chat_end'
                and cfg.get('solver_lr') == 2e-5 and cfg.get('proposer_lr') == 2e-4
                and cfg.get('importance_epsilon') == .25
                and cfg.get('importance_scale_decay') == .9
                and cfg.get('importance_scale_floor') == 1e-12
                and cfg.get('executed_indices') == list(range(3 if repeat else 9))
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('additional_windows') == 64
                and cfg.get('schedule_replay') == ('original_64_first_draw_reused_second_solver_step' if repeat
                                                   else 'original_64_fresh_draw_each_solver_step')
                and cfg.get('runtime_limit_seconds') == (2000 if repeat else 10500)
                and cfg.get('max_solver_tokens') == 64 and cfg.get('max_pixels') == 635904
                and cfg.get('score_replay_tolerance') == 1e-5,
                'separate importance-corrected proposer study and exact bounded contract')
        return True
    if cfg.get('study') not in (CONJUNCTION_TEACHER_STUDY, CONJUNCTION_COVERAGE_STUDY,
                               CONJUNCTION_HORIZON_STUDY, CONJUNCTION_DEFICIT_STUDY, CONJUNCTION_DEPLOYMENT_STUDY):
        return False
    require(cfg.get('schema') == CONJUNCTION_TEACHER_SCHEMA
            and cfg.get('proposer_policy') == 'independent_yes_no_v1'
            and cfg.get('feedback') == ('none_frozen_policy_deployment' if cfg['study'] == CONJUNCTION_DEPLOYMENT_STUDY else
                                       'supported_answer_deficit' if cfg['study'] == CONJUNCTION_DEFICIT_STUDY else 'set_event_logmass')
            and cfg.get('answer_target_ending') == 'chat_end'
            and float(cfg.get('solver_lr', 0)) == 2e-5
            and float(cfg.get('proposer_lr', 0)) == 2e-4,
            'exact natural conjunction study, positive set-event feedback and role rates')
    if cfg['study'] == CONJUNCTION_COVERAGE_STUDY:
        require(cfg.get('probe_profile') in ('coverage67', 'replacement_control0')
                and cfg.get('executed_indices') == [1, 3, 5]
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('original_training_admission_sha256') == CONJUNCTION_ORIGINAL_ADMISSION_SHA
                and cfg.get('runtime_limit_seconds') == 17700
                and isinstance(cfg.get('probe_roster_sha256'), str)
                and len(cfg['probe_roster_sha256']) == 64
                and set(cfg['probe_roster_sha256']) <= set('0123456789abcdef'),
                'exact two probe profiles, three learned indices and unchanged original source bank')
    if cfg['study'] == CONJUNCTION_HORIZON_STUDY:
        require(cfg.get('executed_indices') == list(range(9))
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('original_training_admission_sha256') == CONJUNCTION_ORIGINAL_ADMISSION_SHA
                and cfg.get('original_checkpoint_admission_sha256') ==
                    '990c1779e5323371898dff162d6fbeb296826b96de1c9ab62576183687402c0e'
                and cfg.get('window_offset') == cfg.get('additional_windows') == 64
                and cfg.get('schedule_replay') == 'repeat_original_64_same_order'
                and cfg.get('runtime_limit_seconds') == 17700
                and 'probe_profile' not in cfg and 'probe_roster_sha256' not in cfg,
                'exact original-roster checkpoint continuation and bounded additional horizon')
    if cfg['study'] == CONJUNCTION_DEFICIT_STUDY:
        require(cfg.get('executed_indices') == list(range(9))
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('window_offset') == 0 and cfg.get('additional_windows') == 64
                and cfg.get('schedule_replay') == 'image_choice_targets_16x4'
                and cfg.get('runtime_limit_seconds') == 12500
                and cfg.get('max_solver_tokens') == 64 and cfg.get('max_pixels') == 635904
                and cfg.get('score_replay_tolerance') == 1e-5
                and 'probe_profile' not in cfg and 'probe_roster_sha256' not in cfg,
                'exact direct deficit curriculum, complete population and unchanged native limits')
    if cfg['study'] == CONJUNCTION_DEPLOYMENT_STUDY:
        require(cfg.get('executed_indices') == [0,1,2]
                and cfg.get('execution_profile') == 'fast_frozen_no_cache_v1'
                and cfg.get('bank_sha256') == cfg.get('source_bank_sha256') == CONJUNCTION_ORIGINAL_BANK_SHA
                and cfg.get('window_offset') == 0 and cfg.get('additional_windows') == 64
                and cfg.get('schedule_replay') == 'image_choice_targets_16x4'
                and cfg.get('qualification_windows') == 17 and cfg.get('qualification_barrier_seconds') == 300
                and cfg.get('runtime_limit_seconds') == 5300
                and cfg.get('max_solver_tokens') == 64 and cfg.get('max_pixels') == 635904
                and cfg.get('score_replay_tolerance') == 1e-5
                and 'probe_profile' not in cfg and 'probe_roster_sha256' not in cfg,
                'three frozen P0 deployments, mandatory17-window native equivalence and no-cache execution')
    return True


SEMANTIC_ORIGINAL_ADMISSION_SHA = '8b782fa8f286586f41baf0122c27d0bb307139d5587517ee96950f8267211d58'


def semantic_teacher_config(cfg):
    """One separately released policy representation; historical guards stay fixed."""
    if cfg.get('study') not in (SEMANTIC_TEACHER_STUDY, SEMANTIC_FULL_CREDIT_STUDY, SEMANTIC_FAMILY_CONTROL_STUDY):
        return False
    full_credit = cfg['study'] == SEMANTIC_FULL_CREDIT_STUDY
    require(cfg.get('schema') == 'scoped-packet-teaching-v1'
            and cfg.get('proposer_policy') == 'independent_yes_no_v1'
            and cfg.get('packet_reward_mode') == ('all' if full_credit else 'category_positive')
            and float(cfg.get('solver_lr', 0)) == 2e-5
            and float(cfg.get('proposer_lr', 0)) == 2e-4
            and cfg.get('bank_sha256') == 'f478347b9367ad521fff47cea1e8ea5510bebbbd19a88a322cbbe0a91a9b0be3',
            'exact semantic teacher study, original bank, policy, declared credit and role rates')
    if full_credit:
        require(cfg.get('executed_indices') == [1, 3]
                and cfg.get('phase_concurrency') == {'pilot': 2},
                'only two new learned fits; original frozen controls retain their provenance')
    if cfg['study'] == SEMANTIC_FAMILY_CONTROL_STUDY:
        require(cfg.get('family_control') == 'learned_branch_counts_uniform_assignment_v1'
                and cfg.get('executed_indices') == [0, 2]
                and cfg.get('phase_concurrency') == {'pilot': 2},
                'two separately released frozen family-exposure controls')
    return True


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def address_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big') % (2**31)


def clone_tree(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(clone_tree(item) for item in value)
    return copy.deepcopy(value)


def state_hash(value):
    """Hash exact tensor bytes and canonical containers, independent of torch.save."""
    import torch
    h = hashlib.sha256()
    def add(item):
        if torch.is_tensor(item):
            t = item.detach().cpu().contiguous()
            h.update(b'tensor' + str(t.dtype).encode() + str(tuple(t.shape)).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            h.update(b'dict')
            for key in sorted(item, key=lambda x: (type(x).__name__, repr(x))):
                add(key); add(item[key])
        elif isinstance(item, (list, tuple)):
            h.update(type(item).__name__.encode() + str(len(item)).encode())
            for entry in item:
                add(entry)
        else:
            h.update(type(item).__name__.encode() + repr(item).encode() + b'\0')
    add(value)
    return h.hexdigest()


def append_completion(prompt, tokens, torch):
    require(tokens and prompt['input_ids'].shape[0] == 1, 'single prompt and nonempty completion')
    require(not {'position_ids', 'cache_position'} & set(prompt), 'positions recomputed for complete sequence')
    ids = torch.tensor([tokens], device=prompt['input_ids'].device, dtype=prompt['input_ids'].dtype)
    batch = dict(prompt)
    batch['input_ids'] = torch.cat((prompt['input_ids'], ids), dim=1)
    batch['attention_mask'] = torch.cat((prompt['attention_mask'], torch.ones_like(ids)), dim=1)
    if 'mm_token_type_ids' in prompt:
        batch['mm_token_type_ids'] = torch.cat((prompt['mm_token_type_ids'], torch.zeros_like(ids)), dim=1)
    return batch


def solver_prompt(question):
    try:
        from .auditor_protocol import solver_prompt as canonical
    except ImportError:
        from auditor_protocol import solver_prompt as canonical
    return canonical(question)


class Model:
    """Native FP32 Qwen with separate role adapters; also used by evaluation."""

    def __init__(self, cfg):
        import torch
        import transformers
        import peft
        try:
            from .decoder_checkpoint import install
        except ImportError:
            from decoder_checkpoint import install
        self.torch, self.cfg = torch, cfg
        self.spec = cfg.get('model') or cfg['models'][0]
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one allocated visible GCD')
        require(torch.__version__ == '2.7.1+rocm6.2.4' and transformers.__version__ == '5.12.1'
                and peft.__version__ == '0.18.1', 'pinned native framework versions')
        require(self.spec.get('class', 'Qwen3_5ForConditionalGeneration') == 'Qwen3_5ForConditionalGeneration',
                'qualified Qwen3.5 class')
        require(self.spec.get('revision') == 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', 'qualified model revision')
        semantic_policy = semantic_teacher_config(cfg) or conjunction_teacher_config(cfg)
        if semantic_policy:
            pass  # Exact role rates and independent-policy contract checked above.
        elif cfg.get('study') in PACKET_REWARD_STUDIES:
            require(cfg.get('schema') == 'scoped-packet-teaching-v1'
                    and cfg.get('packet_reward_mode') == PACKET_REWARD_STUDIES[cfg['study']]
                    and float(cfg.get('solver_lr', 2e-5)) == 2e-5
                    and float(cfg.get('proposer_lr', 2e-5)) == 2e-4,
                    'exact separately released packet reward study and matched role rates')
        else:
            require(float(cfg.get('solver_lr', 2e-5)) == float(cfg.get('proposer_lr', 2e-5)) == 2e-5,
                    'frozen pilot role learning rates')
        torch.set_num_threads(7)
        torch.set_float32_matmul_precision('highest')
        self.seed(int(cfg.get('initialization_seed', 2026091901)))
        import transformers.processing_utils as pu
        mapping = pu.MODALITY_TO_BASE_CLASS_MAPPING
        old = mapping.get('tokenizer')
        require(old == ('PreTrainedTokenizerBase', 'MistralCommonBackend'), 'known processor mapping')
        mapping['tokenizer'] = ('PreTrainedTokenizerBase', None)
        try:
            self.processor = transformers.AutoProcessor.from_pretrained(self.spec['path'], local_files_only=True)
        finally:
            mapping['tokenizer'] = old
        if semantic_policy:
            tokenizer = self.processor.tokenizer
            require(all(tokenizer.encode(text, add_special_tokens=False) == [token]
                        and tokenizer.decode([token], skip_special_tokens=False) == text
                        and token not in tokenizer.all_special_ids
                        for text, token in (('YES', 13602), ('NO', 8725))),
                    'exact ordinary single-token semantic policy verbalizers without message end')
        ip = self.processor.image_processor
        size = dict(ip.size)
        require(set(size) == {'shortest_edge', 'longest_edge'}, 'native processor size schema')
        size['longest_edge'] = int(cfg.get('max_pixels', 512 * 28 * 28))
        ip.size = type(ip.size)(**size)
        base = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(self.spec['path'],
            local_files_only=True, dtype=torch.bfloat16, attn_implementation='eager',
            device_map={'': 'cuda:0'}).eval()
        expected = {f'model.language_model.layers.{layer}.self_attn.{proj}': shape
            for layer in (3, 7, 11, 15, 19, 23, 27, 31)
            for proj, shape in [('q_proj', [8192, 4096]), ('k_proj', [1024, 4096]),
                                ('v_proj', [1024, 4096]), ('o_proj', [4096, 4096])]}
        actual = {name: list(module.weight.shape) for name, module in base.named_modules()
            if name.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
            and '.self_attn.' in name and 'language_model' in name
            and 'visual' not in name and 'vision' not in name
            and getattr(getattr(module, 'weight', None), 'ndim', None) == 2}
        require(actual == expected, 'exact qualified 9B LoRA geometry')
        rank = int(cfg.get('lora_mlp_rank', 0)) or 8; targets = sorted(actual)
        if cfg.get('lora_mlp_rank'):  # curriculum: the SOLVER also adapts every layer's MLP (32 dense blocks)
            mlp = {name: list(module.weight.shape) for name, module in base.named_modules()
                   if name.rsplit('.', 1)[-1] in {'gate_proj', 'up_proj', 'down_proj'} and '.mlp.' in name
                   and 'language_model' in name and 'visual' not in name}
            require(mlp == {f'model.language_model.layers.{layer}.mlp.{proj}': shape for layer in range(32)
                             for proj, shape in [('gate_proj', [12288, 4096]), ('up_proj', [12288, 4096]), ('down_proj', [4096, 12288])]},
                    'exact 9B MLP LoRA geometry')
            targets = sorted(actual) + sorted(mlp)
        lora = peft.LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0, bias='none',
            task_type='CAUSAL_LM', target_modules=targets)
        # The Proposer always keeps the released geometry (rank 8, attention of the 8 full-attention layers): it trains
        # at 10x the Solver's rate, and widening it with the Solver collapsed its language (v2, 9 Oct 2026).
        proposer_targets = targets if not cfg.get('lora_mlp_rank') else sorted(actual)
        proposer_lora = copy.deepcopy(lora) if not cfg.get('lora_mlp_rank') else peft.LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0, bias='none', task_type='CAUSAL_LM', target_modules=proposer_targets)
        self.model = peft.get_peft_model(base, lora, adapter_name='solver').eval().float()
        self.model.add_adapter('proposer', proposer_lora)
        self.model.float()
        self.named = {role: [(name, parameter) for name, parameter in self.model.named_parameters()
            if 'lora_' in name and f'.{role}.' in name] for role in ('solver', 'proposer')}
        # (count against our own lists: PEFT rewrites config.target_modules into short suffixes once the adapter is built)
        require(len(self.named['solver']) == 2 * len(targets) and len(self.named['proposer']) == 2 * len(proposer_targets),
                'two adapter tensors per target module and role')
        if not cfg.get('lora_mlp_rank'):  # same geometry: the Proposer starts as an exact copy of the Solver adapter
            with torch.no_grad():
                solver = dict(self.named['solver'])
                for name, parameter in self.named['proposer']:
                    parameter.copy_(solver[name.replace('.proposer.', '.solver.')])
        require(all(not bool(torch.count_nonzero(parameter)) for named in self.named.values()
                    for name, parameter in named if '.lora_B.' in name), 'initial zero-function adapters')
        require({parameter.dtype for parameter in self.model.parameters()} == {torch.float32}, 'all FP32 parameters')
        self.optimizers = {role: torch.optim.AdamW([p for _, p in named],
            lr=float(cfg.get('solver_lr' if role == 'solver' else 'proposer_lr', 2e-5)),
            betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False, fused=False)
            for role, named in self.named.items()}
        self.steps = dict(solver=0, proposer=0)
        eos = self.model.generation_config.eos_token_id
        self.eos = list(eos) if isinstance(eos, list) else [eos]
        require(self.eos and all(type(token) is int for token in self.eos), 'native EOS IDs')
        # Prospective target-only diagnostic: never change generation stopping.
        self.answer_target_ending = cfg.get('answer_target_ending', 'legacy')
        require(self.answer_target_ending in ('legacy', 'chat_end'), 'declared answer target ending')
        require(self.eos == [248044], 'qualified generation stopping remains unchanged')
        self.target_eos_id = self.eos[0]
        if self.answer_target_ending == 'chat_end':
            require(self.processor.tokenizer.eos_token == '<|im_end|>'
                    and self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>') == 248046,
                    'pinned native assistant message-end token')
            self.target_eos_id = 248046
        self.pad = self.processor.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0]
        self.phase, self.graph_live = None, False
        self.p = SimpleNamespace(model=self.model)
        self.activate('solver')
        self.controller = install(self)
        self.calls = dict(generation=0, sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0)
        role_ids = {id(parameter) for named in self.named.values() for _, parameter in named}
        self.base_versions = [(parameter, parameter._version) for parameter in self.model.parameters()
                              if id(parameter) not in role_ids]

    def seed(self, value):
        random.seed(value)
        self.torch.manual_seed(value)
        self.torch.cuda.manual_seed_all(value)

    def reset_aux(self):
        require(not self.graph_live, 'release backward graph before clearing Qwen cache')
        base = self.model.get_base_model()
        base.model.rope_deltas = None
        if hasattr(base, '_cache'):
            base._cache = None

    def activate(self, role):
        require(role in self.named and not self.graph_live, 'valid role and no live graph')
        self.model.set_adapter(role)
        self.model.eval()
        own = {id(p) for _, p in self.named[role]}
        for parameter in self.model.parameters():
            parameter.requires_grad_(id(parameter) in own)
        require({id(p) for p in self.model.parameters() if p.requires_grad} == own,
                'only active role owns gradient parameters')
        self.role = role

    def encode(self, image, prompt):
        self.reset_aux()
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                    {'type': 'text', 'text': prompt}]}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        encoded = self.processor(text=[rendered], images=[image], return_tensors='pt')
        return {key: value.to('cuda:0', dtype=self.torch.float32) if value.is_floating_point()
                else value.to('cuda:0') for key, value in encoded.items()}

    def generation(self, image, prompt, max_new_tokens, seed=None, role='solver', base=False):
        """base=True: every adapter disabled (the untrained model; budget distillation's privileged solutions)."""
        self.activate(role)
        if seed is not None:
            self.seed(seed)
        encoded = self.encode(image, prompt)
        sampled = seed is not None
        kwargs = dict(do_sample=sampled, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=max_new_tokens, eos_token_id=self.eos, pad_token_id=self.pad,
            use_cache=True, return_dict_in_generate=True, output_logits=True, output_scores=True)
        if sampled:
            kwargs.update(temperature=1., top_p=1., top_k=0)
        self.phase = 'generation'
        started = time.monotonic()
        try:
            with self.torch.no_grad(), (self.model.disable_adapter() if base else contextlib.nullcontext()):
                result = self.model.generate(**encoded, **kwargs)
                ids = result.sequences[0, encoded['input_ids'].shape[1]:].tolist()
                require(len(result.logits) == len(ids) and ids, 'literal generated logits aligned')
                require(len(result.scores) == len(ids), 'literal processed generation scores aligned')
                # All inherited logit processors/warpers must preserve the raw
                # distribution. T=1/top-p=1/top-k=0 flags alone do not prove this.
                require(all(self.torch.equal(raw, processed)
                            for raw, processed in zip(result.logits, result.scores)),
                        'sampling/greedy scores exactly equal raw unwarped logits')
                logps = [float(self.torch.log_softmax(value[0].float(), dim=-1)[token])
                         for value, token in zip(result.logits, ids)]
                require(all(math.isfinite(value) for value in logps), 'finite sampled raw log-probabilities')
                del result
            self.calls['generation'] += 1
            return dict(text=self.processor.tokenizer.decode(ids, skip_special_tokens=True,
                clean_up_tokenization_spaces=False), token_ids=ids, token_logprobs=logps,
                terminated=ids[-1] in self.eos, seconds=time.monotonic() - started,
                seed=seed, role='base' if base else role, max_new_tokens=max_new_tokens,
                prompt_tokens=encoded['input_ids'].shape[1], processed_scores_equal_raw=True)
        finally:
            self.phase = None
            self.reset_aux()

    def sequence_logps(self, image, prompt, token_ids, role='solver', grad=False):
        self.activate(role)
        require(token_ids and all(type(token) is int and token >= 0 for token in token_ids), 'literal completion IDs')
        encoded = self.encode(image, prompt)
        batch = append_completion(encoded, token_ids, self.torch)
        self.phase = 'gradient' if grad else 'sequence'
        try:
            with self.torch.set_grad_enabled(grad):
                result = self.model(**batch, use_cache=False, return_dict=True,
                    logits_to_keep=len(token_ids) + 1)
                logits = result.logits[0, :-1]
                require(logits.dtype == self.torch.float32 and logits.shape == (len(token_ids), 248320),
                        'native completion logit shape and precision')
                require(bool(self.torch.isfinite(logits).all()), 'finite full logits')
                target = batch['input_ids'][0, -len(token_ids):]
                values = -self.torch.nn.functional.cross_entropy(logits, target, reduction='none')
                require(values.requires_grad == grad, 'requested autograd connectivity')
            self.calls['sequence'] += 1
            self.graph_live = bool(grad)
            return values
        finally:
            if not self.graph_live:
                self.phase = None
                self.reset_aux()

    def reference_logps(self, image, prompt, token_ids):
        """Per-token log-probabilities of a completion under the frozen base model (every adapter disabled), no
        gradient; the active role and its gradient flags are restored afterwards."""
        require(not self.graph_live and token_ids and all(type(token) is int and token >= 0 for token in token_ids),
                'literal completion IDs outside graphs')
        role = self.role
        encoded = self.encode(image, prompt)
        batch = append_completion(encoded, token_ids, self.torch)
        self.phase = 'sequence'
        try:
            with self.torch.no_grad(), self.model.disable_adapter():
                result = self.model(**batch, use_cache=False, return_dict=True, logits_to_keep=len(token_ids) + 1)
                logits = result.logits[0, :-1]
                require(logits.dtype == self.torch.float32 and logits.shape == (len(token_ids), 248320),
                        'native completion logit shape and precision')
                require(bool(self.torch.isfinite(logits).all()), 'finite full logits')
                target = batch['input_ids'][0, -len(token_ids):]
                values = -self.torch.nn.functional.cross_entropy(logits, target, reduction='none')
            self.calls['sequence'] += 1
            return values
        finally:
            self.phase = None
            self.reset_aux()
            self.activate(role)

    def sequence_logits(self, image, prompt, token_ids, role='solver', grad=False, base=False):
        """Full next-token logits [T, vocab] at every completion position (budget distillation, src/budget_window.py).
        base=True: every adapter disabled and no gradient (the frozen teacher); the active role is restored afterwards."""
        require(token_ids and all(type(token) is int and token >= 0 for token in token_ids), 'literal completion IDs')
        require(not (base and grad), 'the disabled-adapter teacher takes no gradient')
        if base:
            require(not self.graph_live, 'teacher logits outside graphs')
            role = self.role
        else:
            self.activate(role)
        encoded = self.encode(image, prompt)
        batch = append_completion(encoded, token_ids, self.torch)
        self.phase = 'gradient' if grad else 'sequence'
        try:
            context = self.model.disable_adapter() if base else contextlib.nullcontext()
            with self.torch.set_grad_enabled(grad), context:
                result = self.model(**batch, use_cache=False, return_dict=True, logits_to_keep=len(token_ids) + 1)
                logits = result.logits[0, :-1]
                require(logits.dtype == self.torch.float32 and logits.shape == (len(token_ids), 248320),
                        'native completion logit shape and precision')
                require(bool(self.torch.isfinite(logits).all()), 'finite full logits')
            self.calls['sequence'] += 1
            self.graph_live = bool(grad)
            return logits
        finally:
            if not self.graph_live:
                self.phase = None
                self.reset_aux()
                if base:
                    self.activate(role)

    def finish_backward(self):
        """Caller has discarded the completed, non-retained graph."""
        require(self.graph_live and self.phase == 'gradient', 'one completed live backward')
        self.calls['backward'] += 1
        self.graph_live = False
        self.phase = None
        self.reset_aux()

    def target_ids(self, answer):
        require(type(answer) is str and answer.strip(), 'nonempty constructed target')
        ids = self.processor.tokenizer.encode(answer, add_special_tokens=False)
        require(ids and not set(ids) & set(self.processor.tokenizer.all_special_ids), 'ordinary answer tokens')
        return ids + [self.target_eos_id]

    def capture_role(self, role, include_rng=True):
        require(not self.graph_live, 'capture outside graphs')
        value = dict(role=role, parameters={name: parameter.detach().cpu().clone()
            for name, parameter in self.named[role]}, optimizer=clone_tree(self.optimizers[role].state_dict()),
            step=self.steps[role])
        if include_rng:
            value['rng'] = dict(python=random.getstate(), torch=self.torch.get_rng_state().clone(),
                               cuda=[value.clone() for value in self.torch.cuda.get_rng_state_all()])
        return value

    def restore_role(self, value):
        require(not self.graph_live, 'restore outside graphs')
        role = value['role']
        require(set(value['parameters']) == {name for name, _ in self.named[role]}, 'complete exact role snapshot')
        self.model.zero_grad(set_to_none=True)
        with self.torch.no_grad():
            for name, parameter in self.named[role]:
                source = value['parameters'][name]
                require(source.shape == parameter.shape and source.dtype == parameter.dtype, 'role tensor shape/dtype')
                parameter.copy_(source)
        # load_state_dict may retain a CPU Adam step tensor by reference. Clone
        # the tree so a subsequent shadow step cannot mutate its incoming state.
        self.optimizers[role].load_state_dict(clone_tree(value['optimizer']))
        self.steps[role] = value['step']
        if 'rng' in value:
            random.setstate(value['rng']['python'])
            self.torch.set_rng_state(value['rng']['torch'])
            self.torch.cuda.set_rng_state_all(value['rng']['cuda'])
        self.activate(role)
        self.reset_aux()
        require(state_hash(self.capture_role(role, include_rng='rng' in value)) == state_hash(value),
                'complete role/optimizer/RNG restoration')

    def load_checkpoint(self, path, role='solver', allow_qualification=False):
        checkpoint = self.torch.load(path, map_location='cpu', weights_only=False)
        require(checkpoint.get('model') == self.spec, 'checkpoint binds the current base model')
        require(allow_qualification or checkpoint.get('qualification') is False,
                'qualification endpoints cannot be evaluated as trained models')
        value = checkpoint['roles'][role] if 'roles' in checkpoint else checkpoint
        self.restore_role(value)
        return checkpoint

    def step(self, role):
        own = {id(parameter) for _, parameter in self.named[role]}
        require(all(parameter.grad is None for parameter in self.model.parameters() if id(parameter) not in own),
                'no inactive role or backbone gradients')
        parameters = [parameter for _, parameter in self.named[role]]
        before = state_hash(dict(self.named[role]))
        require(all(parameter.grad is not None and bool(self.torch.isfinite(parameter.grad).all())
                    for parameter in parameters), 'finite gradients for every role parameter')
        norm = float(self.torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True, foreach=False))
        self.optimizers[role].step()
        self.steps[role] += 1
        self.calls[role + '_optimizer'] += 1
        self.model.zero_grad(set_to_none=True)
        require(all(bool(self.torch.isfinite(parameter).all()) for parameter in parameters), 'finite updated adapters')
        require(all(parameter._version == version for parameter, version in self.base_versions), 'unchanged frozen backbone')
        optimizer = self.optimizers[role]
        require(set(optimizer.state) == set(parameters) and
                all(float(optimizer.state[parameter]['step']) == self.steps[role] for parameter in parameters),
                'every Adam step matches the logical role optimizer count')
        self.last_step = dict(role=role, logical_step=self.steps[role], parameter_before=before,
            parameter_after=state_hash(dict(self.named[role])))
        self.last_step['parameters_changed'] = self.last_step['parameter_before'] != self.last_step['parameter_after']
        return norm


def save_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def authenticate(project, root):
    manifest = json.loads((root / 'freeze.json').read_text())
    for rel, expected in manifest['source'].items():
        require(sha(project / rel) == expected, 'source bytes differ: ' + rel)
    for rel, expected in manifest['run'].items():
        require(sha(root / rel) == expected, 'run bytes differ: ' + rel)
    return manifest


def run(project, root, index, qualify=False):
    try:
        from . import verified_tasks as tasks
    except ImportError:
        import verified_tasks as tasks
    authenticate(project, root)
    cfg = json.loads((root / 'config.json').read_text())
    worker = cfg['workers'][index]
    arm, seed = worker['arm'], worker['seed']
    require(arm in ('fixed', 'learned'), 'fixed or learned proposer')
    require(float(cfg.get('invalid_penalty', .1)) == .1 and int(cfg.get('max_proposer_tokens', 96)) == 96,
            'frozen invalid penalty and proposer cap')
    rounds = 2 if qualify else int(cfg.get('rounds', 32))
    batch_size = 2 if qualify else int(cfg.get('batch_size', 8))
    probe_size = 2 if qualify else int(cfg.get('probe_size', 8))
    require(batch_size % 2 == probe_size % 2 == 0, 'balanced even task batches')
    namespace = 'qualification' if qualify else 'training'
    out = root / ('qualification' if qualify else 'outputs') / str(index)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    font = cfg['font_path']
    model = None
    stream = (out / 'records.jsonl').open('x', buffering=1)
    def emit(kind, **fields):
        record = dict(kind=kind, worker=index, arm=arm, seed=seed, elapsed_seconds=time.monotonic()-started, **fields)
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        print(json.dumps({key: record[key] for key in ('kind', 'worker', 'elapsed_seconds')}, sort_keys=True), flush=True)
    def live(phase, **fields):
        temporary = out / 'live.tmp'
        temporary.write_text(json.dumps(dict(phase=phase, elapsed_seconds=time.monotonic()-started, **fields), sort_keys=True))
        temporary.replace(out / 'live.json')
    try:
        live('loading')
        model = Model({**cfg, 'initialization_seed': seed})
        emit('entry', versions=dict(torch=model.torch.__version__), max_pixels=dict(model.processor.image_processor.size),
             model= model.spec, qualification=qualify, rounds=rounds, batch_size=batch_size, probe_size=probe_size,
             initial_roles={role: state_hash(model.capture_role(role, include_rng=False)) for role in model.named},
             labels_source='procedural_executor_only', benchmark_references_loaded=False)
        def measure(probes):
            losses = []
            for scene, task in probes:
                image = tasks.render(scene, font)
                try:
                    with model.torch.no_grad():
                        lp = model.sequence_logps(image, solver_prompt(task['question']), model.target_ids(task['answer']), grad=False)
                        losses.append(math.fsum((-lp).detach().cpu().double().tolist()) / len(lp))
                    del lp
                finally:
                    image.close()
            return math.fsum(losses) / len(losses), losses
        qualified_replay = False
        nonzero_updates = dict(solver=0, proposer=0)
        for round_index in range(rounds):
            live('round_start', round=round_index)
            scenes = [tasks.make_scene('table' if i % 2 == 0 else 'chart',
                address_seed(seed, namespace, 'train', round_index, i), 'train', font) for i in range(batch_size)]
            probes = []
            for i in range(probe_size):
                scene = tasks.make_scene('table' if i % 2 == 0 else 'chart',
                    address_seed(seed, namespace, 'probe', round_index, i), 'probe', font)
                probes.append((scene, tasks.fixed_task(scene, round_index * (probe_size // 2) + i // 2)))
            incoming = model.capture_role('solver')
            if qualify and round_index == 1:
                require(incoming['step'] > 0 and incoming['optimizer']['state'],
                        'second qualification round must exercise populated solver Adam restoration')
            incoming_hash = state_hash(incoming)
            p_before = model.capture_role('proposer', include_rng=False)
            p_hash = state_hash(p_before)
            before, probe_losses = measure(probes)
            if qualify:
                repeated, repeated_losses = measure(probes)
                require(abs(before-repeated) <= 1e-7 and
                        max(abs(a-b) for a,b in zip(probe_losses, repeated_losses)) <= 1e-7,
                        'repeated frozen probe measurements agree')
                emit('probe_repeat', first=before, repeated=repeated, absolute_difference=abs(before-repeated))
            emit('round_start', round=round_index, solver_state=incoming_hash, proposer_state=p_hash,
                 probe_before=before, probe_losses=probe_losses, probes=[dict(scene=s, task=t) for s, t in probes])
            branches = []
            for branch_index in (0, 1):
                require(state_hash(incoming) == incoming_hash, 'incoming shadow snapshot immutable before restore')
                model.restore_role(incoming)
                require(state_hash(model.capture_role('proposer', include_rng=False)) == p_hash, 'solver restore preserves proposer')
                actions = []
                for i, scene in enumerate(scenes):
                    live('proposal', round=round_index, branch=branch_index, item=i)
                    image = tasks.render(scene, font)
                    prompt = tasks.proposer_prompt(scene)
                    try:
                        draw = model.generation(image, prompt, 96,
                            address_seed(seed, namespace, 'proposer', round_index, branch_index, i), role='proposer')
                        task = tasks.compile_task(scene, draw['text'])
                        if not draw['terminated']:
                            task = dict(task, valid=False, reason='truncated_proposal')
                        if qualify and not qualified_replay:
                            replay = model.sequence_logps(image, prompt, draw['token_ids'], role='proposer', grad=False)
                            errors = [abs(a - b) for a, b in zip(replay.detach().cpu().tolist(), draw['token_logprobs'])]
                            require(len(errors) == len(draw['token_ids']) and math.fsum(errors)/len(errors) <= .005
                                    and max(errors) <= .05, 'generation/teacher-forcing raw log-probability alignment')
                            emit('logprob_replay', mean_error=math.fsum(errors)/len(errors), max_error=max(errors), tokens=len(errors))
                            qualified_replay = True
                            del replay
                    finally:
                        image.close()
                    actions.append(dict(scene=scene, prompt=prompt, draw=draw, task=task))
                    emit('proposal', round=round_index, branch=branch_index, item=i, **actions[-1])
                require(state_hash(model.capture_role('proposer', include_rng=False)) == p_hash, 'unchanged proposer for both batches')
                # Proposer sampling intentionally used branch-specific seeds.
                # Reset the full solver snapshot again so solver updates begin
                # from identical weights, moments, counters and RNG as promised.
                require(state_hash(incoming) == incoming_hash, 'incoming snapshot immutable after proposal sampling')
                model.restore_role(incoming)
                model.activate('solver')
                model.model.zero_grad(set_to_none=True)
                valid = sum(action['task']['valid'] for action in actions)
                solver_loss = 0.
                for i, action in enumerate(actions):
                    if not action['task']['valid']:
                        continue
                    live('solver_backward', round=round_index, branch=branch_index, item=i)
                    image = tasks.render(action['scene'], font)
                    try:
                        lp = model.sequence_logps(image, solver_prompt(action['task']['question']),
                            model.target_ids(action['task']['answer']), grad=True)
                        loss = -lp.mean() / batch_size
                        solver_loss += float(loss.detach())
                        loss.backward()
                        del loss, lp
                        model.finish_backward()
                    finally:
                        image.close()
                norm = model.step('solver') if valid else None
                solver_step_record = dict(model.last_step) if valid else None
                if norm is not None and norm > 0 and model.last_step['parameters_changed']:
                    nonzero_updates['solver'] += 1
                require(state_hash(incoming) == incoming_hash, 'shadow step preserves immutable incoming state')
                require(state_hash(model.capture_role('proposer', include_rng=False)) == p_hash, 'solver update preserves proposer')
                after, after_losses = measure(probes)
                utility = before - after - .1 * (batch_size-valid) / batch_size
                endpoint = model.capture_role('solver')
                branches.append(dict(actions=actions, endpoint=endpoint, utility=utility))
                emit('branch', round=round_index, branch=branch_index, valid=valid, attempted=batch_size,
                     solver_loss=solver_loss, solver_gradient_norm=norm, solver_optimizer_skipped=not bool(valid),
                     solver_step=solver_step_record,
                     probe_before=before, probe_after=after, probe_losses_after=after_losses,
                     invalid_penalty=.1*(batch_size-valid)/batch_size, utility=utility,
                     incoming_state=incoming_hash, endpoint_state=state_hash(endpoint),
                     logical_solver_steps=model.steps['solver'], physical_calls=dict(model.calls))
                if qualify:
                    require(state_hash(incoming) == incoming_hash, 'incoming state immutable before qualification rollback')
                    model.restore_role(incoming)
                    rollback, rollback_losses = measure(probes)
                    require(abs(rollback-before) <= 1e-7 and
                            max(abs(a-b) for a,b in zip(probe_losses, rollback_losses)) <= 1e-7,
                            'restored solver/Adam reproduces incoming probe losses')
                    emit('probe_rollback', branch=branch_index, before=before, restored=rollback,
                         absolute_difference=abs(rollback-before))
            commit = address_seed(seed, namespace, 'independent_commit', round_index) % 2
            require(state_hash(incoming) == incoming_hash, 'incoming state immutable before commitment')
            model.restore_role(branches[commit]['endpoint'])
            solver_committed = state_hash(model.capture_role('solver', include_rng=False))
            utility_difference = branches[0]['utility'] - branches[1]['utility']
            p_norm = p_loss = None
            if arm == 'learned':
                model.activate('proposer')
                model.model.zero_grad(set_to_none=True)
                p_loss = 0.
                for branch_index, branch in enumerate(branches):
                    coefficient = (-.5 if branch_index == 0 else .5) * utility_difference
                    for i, action in enumerate(branch['actions']):
                        live('proposer_backward', round=round_index, branch=branch_index, item=i)
                        image = tasks.render(action['scene'], font)
                        try:
                            lp = model.sequence_logps(image, action['prompt'], action['draw']['token_ids'], role='proposer', grad=True)
                            loss = coefficient * lp.double().sum()
                            p_loss += float(loss.detach())
                            emit('proposer_score', round=round_index, branch=branch_index, item=i,
                                 coefficient=coefficient, token_logprobs=lp.detach().cpu().tolist(),
                                 loss=float(loss.detach()), token_count=len(lp))
                            loss.backward()
                            del loss, lp
                            model.finish_backward()
                        finally:
                            image.close()
                p_norm = model.step('proposer')
                if p_norm > 0 and model.last_step['parameters_changed']:
                    nonzero_updates['proposer'] += 1
            else:
                require(state_hash(model.capture_role('proposer', include_rng=False)) == p_hash, 'frozen proposer remains unchanged')
            require(state_hash(model.capture_role('solver', include_rng=False)) == solver_committed, 'proposer update preserves committed solver')
            emit('round_complete', round=round_index, commit_branch=commit, utility_difference=utility_difference,
                 proposer_loss=p_loss, proposer_gradient_norm=p_norm, steps=dict(model.steps), calls=dict(model.calls),
                 proposer_step=dict(model.last_step) if arm == 'learned' else None,
                 solver_state=solver_committed, proposer_state=state_hash(model.capture_role('proposer', include_rng=False)))
        if qualify:
            require(model.calls['solver_optimizer'] >= 2 and nonzero_updates['solver'] > 0
                    and (arm == 'fixed' or nonzero_updates['proposer'] > 0),
                    'qualification must exercise nonzero finite gradients and actual role parameter updates')
        checkpoint = dict(schema='verified-question-test-v1', model=model.spec,
            roles={role: model.capture_role(role) for role in model.named}, calls=dict(model.calls),
            config_sha256=sha(root/'config.json'), qualification=qualify)
        model.torch.save(checkpoint, out/'checkpoint.pt')
        stream.close()
        receipt = dict(status='COMPLETE', arm=arm, seed=seed, qualification=qualify, rounds=rounds,
            logical_steps=dict(model.steps), calls=dict(model.calls), checkpoint_sha256=sha(out/'checkpoint.pt'),
            nonzero_parameter_updates=nonzero_updates,
            records_sha256=sha(out/'records.jsonl'), elapsed_seconds=time.monotonic()-started,
            peak_allocated_bytes=model.torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=model.torch.cuda.max_memory_reserved(), checkpoint_controller=model.controller.snapshot(),
            benchmark_references_loaded=False, labels_source='procedural_executor_only')
        save_json(out/'complete.json', receipt)
        live('complete', **{key: value for key, value in receipt.items() if key != 'elapsed_seconds'})
    except BaseException as error:
        if not stream.closed:
            stream.close()
        save_json(out/'failure.json', dict(error=type(error).__name__+': '+str(error), traceback=traceback.format_exc(),
            elapsed_seconds=time.monotonic()-started, calls=None if model is None else model.calls))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--qualify', action='store_true')
    args = parser.parse_args()
    run(args.project, args.run, args.index, args.qualify)


if __name__ == '__main__':
    main()
