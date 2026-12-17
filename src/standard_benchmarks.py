"""Public-only standard benchmark inference on the existing native Model.

No reference labels, archived runtime imports, or training occur here. The
benchmark-specific changes are multimodal prompt assembly and two stop IDs.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback

from PIL import Image, ImageOps

from .verified_train import Model, authenticate, require, sha, state_hash

SCHEMA = 'natural-standard-benchmarks-v1'
STUDY = 'natural-standard-benchmarks-20260921-001'
SEEDS = (2026092012, 2026092013, 2026092014)
ENDPOINTS = ['base'] + [f'p128_{s}' for s in SEEDS] + [f'p0_{s}' for s in SEEDS]
COUNTS = dict(mmmu=900, aokvqa=1145, textvqa=5000)
CAPS = dict(mmmu=512, aokvqa=64, textvqa=64)
SCALE_STUDY = 'natural-conjunction-scale-benchmarks-20260922-001'
SCALE_SCHEMA = 'natural-conjunction-scale-benchmarks-v1'
SCALE_ENDPOINTS = ['base'] + [f'learned_{s}' for s in SEEDS] + [f'frozen_{s}' for s in SEEDS]
SCALE_CAPS = dict(mmmu=2048, aokvqa=64, textvqa=64)
SCALE_MILESTONES = (500, 1000, 2500, 5000)
STOPS = [248044, 248046]
PIXELS = 1048576
FULL_SHARDS = 16
IMAGE_TOKEN = re.compile(r'<image ([1-9][0-9]*)>')
ROW_KEYS = {'index', 'request_id', 'question', 'images', 'dataset', 'global_index'}
IMAGE_KEYS = {'slot', 'image_id', 'image_relpath', 'image_sha256', 'image_rgb_sha256', 'width', 'height'}
PROCESSOR_FILES = ('chat_template.jinja', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json')


def benchmark_profile(study=STUDY):
    """Explicit profiles; the original public/inference contract stays the default."""
    require(study in (STUDY, SCALE_STUDY), 'declared benchmark study')
    scale = study == SCALE_STUDY
    return dict(schema=SCALE_SCHEMA if scale else SCHEMA,
                endpoints=SCALE_ENDPOINTS if scale else ENDPOINTS,
                caps=SCALE_CAPS if scale else CAPS,
                runtime=dict(smoke=1170, full=7100) if scale else dict(smoke=570, full=3500),
                parent_wall=dict(smoke=1200, full=7200) if scale else dict(smoke=600, full=3600))


def scale_endpoint_panel(cfg, endpoints, mappings):
    """Bind all six roles to one completely admitted milestone before inference."""
    step = cfg['milestone_step']
    require(type(step) is int and step in SCALE_MILESTONES, 'one declared solver milestone')
    require([e['endpoint'] for e in endpoints] == SCALE_ENDPOINTS, 'literal scaling endpoint order')
    trained = endpoints[1:]
    require(len({(e['checkpoint_admission'], e['checkpoint_admission_sha256']) for e in trained}) == 1,
            'all six endpoints share one complete stage admission')
    path = resolve(trained[0]['checkpoint_admission'], mappings)
    require(sha(path) == trained[0]['checkpoint_admission_sha256'], 'literal scaling stage admission')
    admitted = read(path)
    require(admitted['schema'] == 'natural-conjunction-scale-stage-admission-v1'
            and admitted['study'] == 'natural-conjunction-scale-20260922-001'
            and admitted['status'] == 'PASS' and admitted['implementation_pass'] is True
            and admitted['references_loaded'] is False and admitted['next_window'] == step // 2
            and admitted['complete_workers'] == 6 and len(admitted['workers']) == 6
            and {r['worker'] for r in admitted['workers']} == set(range(6)),
            'complete six-worker scaling milestone admission')
    by_worker = {r['worker']: r for r in admitted['workers']}
    for i, endpoint in enumerate(trained):
        row = by_worker[i]
        expected_steps = dict(solver=step, proposer=step // 2 if i < 3 else 0)
        require(endpoint['source_worker'] == i and endpoint['seed'] == SEEDS[i % 3]
                and row['seed'] == SEEDS[i % 3] and row['arm'] == ('learned' if i < 3 else 'frozen')
                and endpoint['solver_steps'] == step
                and endpoint['historical_proposer_steps'] == expected_steps['proposer']
                and row['logical_steps'] == expected_steps and row['end_window'] == step // 2
                and row['checkpoint_path'] == endpoint['checkpoint']
                and row['checkpoint_sha256'] == endpoint['checkpoint_sha256']
                and row['roles']['solver']['role_state_sha256'] == endpoint['solver_role_sha256'],
                'exact scaling arm/seed/milestone/checkpoint/solver role')


def include_base(cfg):
    if cfg.get('study', STUDY) != SCALE_STUDY:
        require(not cfg.get('base_reuse'), 'original profile never reuses a scaling baseline')
        return True
    require((cfg['milestone_step'] == 500) == (cfg.get('base_reuse') is None),
            'one new S500 baseline, explicitly reused at later milestones')
    return cfg.get('base_reuse') is None


def scale_base_metadata(cfg, mappings):
    """Metadata-only base reuse gate; prediction rows remain unopened here."""
    descriptor = cfg['base_reuse']
    path = resolve(descriptor['admission_path'], mappings)
    require(sha(path) == descriptor['admission_sha256'], 'literal prior base admission')
    cap = read(path)
    require(cap['schema'] == 'natural-conjunction-scale-base-admission-v1' and cap['status'] == 'PASS'
            and cap['origin_milestone_step'] == 500 and cap['generations'] == 7045
            and cap['references_loaded'] is False, 'one complete admitted new-cap baseline')
    contract = ('model', 'initialization_seed', 'generation_seed', 'max_pixels', 'token_caps',
                'stop_token_ids', 'thinking', 'do_sample', 'requests_sha256', 'public_image_manifest_sha256')
    require(cap['inference_contract'] == {k: cfg[k] for k in contract}, 'identical base inference and public population')
    origin = resolve(cap['root'], mappings)
    require(set(cap['control_sha256']) == {'config.json','freeze.json','full/native_admission.json','full/evaluation_admission.json'}, 'exact prior base controls')
    require(set(cap['artifact_sha256']) == {f'full/outputs/{7*s}/{name}' for s in range(48)
            for name in ('entry.json','records.jsonl','complete.json','live.json')}, 'all 192 original base artifacts')
    for name, digest in cap['control_sha256'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and sha(origin/name) == digest,
                'literal prior native and token admission chain')
    token = read(origin/'full/evaluation_admission.json')
    require(token['schema'] == 'natural-conjunction-scale-benchmarks-evaluation-admission-v1'
            and token['status'] == 'PASS' and token['phase'] == 'full' and token['complete_workers'] == 336
            and token['generations'] == 49315 and token['references_loaded'] is False
            and token['native_admission_sha256'] == cap['control_sha256']['full/native_admission.json'],
            'complete original seven-state token admission')
    return cap, origin


def export_scale_base(root, cells, receipt):
    """Publish once, only after complete native input/token admission; no scores."""
    root = Path(root); cfg = read(root/'config.json')
    require(cfg['study'] == SCALE_STUDY and cfg['milestone_step'] == 500 and include_base(cfg)
            and receipt == read(root/'full/evaluation_admission.json') and receipt['status'] == 'PASS'
            and receipt['generations'] == 49315 and receipt['complete_workers'] == 336,
            'complete first-panel admission before base export')
    require(set(cells) == set(SCALE_ENDPOINTS) and all(len(v) == 7045 for v in cells.values()), 'complete seven endpoints')
    native = read(root/'full/native_admission.json')
    names = {f'full/outputs/{7*s}/{name}' for s in range(48)
             for name in ('entry.json', 'records.jsonl', 'complete.json', 'live.json')}
    artifacts = {n: native['artifact_sha256'][n] for n in sorted(names)}
    values = []
    for name, digest in artifacts.items():
        require(sha(root/name) == digest, 'unchanged original base artifact')
        if name.endswith('/records.jsonl'):
            values.extend(json.loads(line) for line in (root/name).open())
    values.sort(key=lambda r: r['global_index'])
    require(values == cells['base'] and all(v['milestone_step'] == 0 for v in values), 'literal base rows, no relabeling')
    save(root/'full/base_cells.json', values)
    contract = ('model', 'initialization_seed', 'generation_seed', 'max_pixels', 'token_caps',
                'stop_token_ids', 'thinking', 'do_sample', 'requests_sha256', 'public_image_manifest_sha256')
    native_root = cfg['native_root']
    cap = dict(schema='natural-conjunction-scale-base-admission-v1', status='PASS', root=native_root,
        origin_milestone_step=500, generations=7045, inference_contract={k:cfg[k] for k in contract},
        control_sha256={n:sha(root/n) for n in ('config.json','freeze.json','full/native_admission.json','full/evaluation_admission.json')},
        processor_identity=receipt['processor_identity'], artifact_sha256=artifacts,
        cells_sha256=sha(root/'full/base_cells.json'), references_loaded=False)
    save(root/'full/base_admission.json', cap)
    return dict(admission_path=str(Path(native_root)/'full/base_admission.json'), admission_sha256=sha(root/'full/base_admission.json'))


def load_scale_base(cfg, mappings, identity):
    cap, origin = scale_base_metadata(cfg, mappings)
    require(cap['processor_identity'] == identity, 'unchanged independent processor/tokenizer')
    require(sha(origin/'full/base_cells.json') == cap['cells_sha256'], 'literal admitted base row capsule')
    values = []
    for name, digest in cap['artifact_sha256'].items():
        require(sha(origin/name) == digest, 'unchanged prior base native bytes')
        if name.endswith('/records.jsonl'):
            values.extend(json.loads(line) for line in (origin/name).open())
    values.sort(key=lambda r: r['global_index'])
    require(values == read(origin/'full/base_cells.json') and len(values) == 7045
            and [v['global_index'] for v in values] == list(range(7045))
            and all(v['study'] == SCALE_STUDY and v['endpoint'] == 'base' and v['milestone_step'] == 0 for v in values),
            'complete unmodified base native population')
    return values


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def resolve(value, mappings):
    p = Path(value)
    choices = [(len(Path(a).parts), Path(b) / p.relative_to(a)) for a, b in mappings.items()
               if p == Path(a) or Path(a) in p.parents]
    return max(choices, key=lambda item: item[0])[1] if choices else p


def content_spec(question, slots):
    require(isinstance(question, str) and question.strip(), 'nonempty literal public prompt')
    require(len(slots) == len(set(slots)) and slots and all(type(s) is int and s > 0 for s in slots), 'unique image slots')
    matches = list(IMAGE_TOKEN.finditer(question))
    require(matches and {int(m.group(1)) for m in matches} == set(slots)
            and not re.search(r'<\s*image\b', IMAGE_TOKEN.sub('', question), re.I), 'exact referenced image slots')
    result, cursor = [], 0
    for match in matches:
        if match.start() > cursor:
            result.append(dict(type='text', text=question[cursor:match.start()]))
        result.append(dict(type='image', slot=int(match.group(1))))
        cursor = match.end()
    if cursor < len(question):
        result.append(dict(type='text', text=question[cursor:]))
    return result


def validate_requests(rows):
    require(len(rows) == 7045 and Counter(r['dataset'] for r in rows) == COUNTS, 'all official public populations')
    require(len({r['request_id'] for r in rows}) == 7045, 'unique domain-prefixed identities')
    offsets = dict(mmmu=0, aokvqa=900, textvqa=2045)
    for position, row in enumerate(rows):
        require(set(row) == ROW_KEYS and row['global_index'] == position
                and row['index'] == position - offsets[row['dataset']], 'ordered public-only request schema')
        for im in row['images']:
            rel = Path(im['image_relpath'])
            require(set(im) == IMAGE_KEYS and not rel.is_absolute() and '..' not in rel.parts
                    and all(type(im[k]) is int and im[k] > 0 for k in ('width', 'height')),
                    'public image metadata without labels')
        content_spec(row['question'], [im['slot'] for im in row['images']])


def workers(phase, full_shards=FULL_SHARDS, *, study=STUDY, with_base=True):
    require(phase in ('smoke', 'full'), 'two declared inference phases')
    require(type(full_shards) is int and full_shards in (16, 48), 'qualified full shard count')
    require(with_base or study == SCALE_STUDY, 'only scaling may reuse base')
    endpoints = list(enumerate(benchmark_profile(study)['endpoints']))[0 if with_base else 1:]
    return [dict(worker=len(endpoints) * shard + index, endpoint=endpoint, endpoint_index=endpoint_index,
                 shard=shard, shards=1 if phase == 'smoke' else full_shards)
            for shard in range(1 if phase == 'smoke' else full_shards)
            for index, (endpoint_index, endpoint) in enumerate(endpoints)]


def layout_shards(cfg):
    count = cfg.get('full_shards', FULL_SHARDS)
    study = cfg.get('study', STUDY)
    with_base = include_base(cfg); width = 7 if with_base else 6
    require(study != SCALE_STUDY or count == 48, 'scaling uses exactly 48 full shards')
    require(type(count) is int and count in (16, 48), 'declared 16 or 48 full shards')
    require(cfg['phase_workers'] == {p: workers(p, count, study=study, with_base=with_base) for p in ('smoke', 'full')}
            and cfg['phase_groups'] == dict(smoke=[list(range(width))],
                full=[list(range(width*s, width*s+width)) for s in range(count)]), 'literal complete physical phase layout')
    return count


def rows_for(cfg, rows, worker, phase):
    count = layout_shards(cfg)
    require(worker in workers(phase, count, study=cfg.get('study', STUDY), with_base=include_base(cfg)), 'fixed endpoint/shard ownership')
    if phase == 'smoke':
        ids = cfg['smoke_request_indices']
        require(ids == sorted(set(ids)) and ids and all(type(i) is int and 0 <= i < 7045 for i in ids), 'fixed public smoke indices')
        return [rows[i] for i in ids]
    return [r for r in rows if r['global_index'] % count == worker['shard']]


def load_images(cfg, row, mappings):
    result = {}
    try:
        for desc in row['images']:
            path = resolve(str(Path(cfg['image_roots'][row['dataset']]) / desc['image_relpath']), mappings)
            require(path.is_file() and not path.is_symlink() and sha(path) == desc['image_sha256'], 'literal public image bytes')
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
                image.load()
            require(list(image.size) == [desc['width'], desc['height']]
                    and hashlib.sha256(image.tobytes()).hexdigest() == desc['image_rgb_sha256'], 'public RGB/dimensions')
            result[desc['slot']] = image
        return result
    except BaseException:
        for image in result.values():
            image.close()
        raise


def encode_public(processor, row, images):
    spec = content_spec(row['question'], sorted(images))
    content = [dict(type='image', image=images[p['slot']]) if p['type'] == 'image'
               else dict(type='text', text=p['text']) for p in spec]
    rendered = processor.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
    ordered_images = [images[p['slot']] for p in spec if p['type'] == 'image']
    encoded = processor(text=[rendered], images=ordered_images, return_tensors='pt')
    return encoded, rendered, [p['slot'] for p in spec if p['type'] == 'image']


def input_binding(encoded, rendered, occurrences):
    tensors = {}
    for key, value in encoded.items():
        value = value.detach().cpu().contiguous()
        tensors[key] = dict(shape=list(value.shape), dtype=str(value.dtype),
                            sha256=hashlib.sha256(value.numpy().tobytes(order='C')).hexdigest())
    return dict(rendered_prompt=rendered, rendered_prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                input_ids=encoded['input_ids'].detach().cpu().tolist()[0], tensors=tensors,
                image_occurrence_slots=occurrences,
                image_grid_thw=encoded['image_grid_thw'].detach().cpu().tolist())


def load_cpu_processor(path):
    """Load only public processor assets using the native Model's exact shim."""
    import torch
    import transformers
    import transformers.processing_utils as pu
    torch.set_num_threads(7)
    require(transformers.__version__ == '5.12.1', 'qualified processor implementation version')
    mapping = pu.MODALITY_TO_BASE_CLASS_MAPPING
    old = mapping.get('tokenizer')
    require(old == ('PreTrainedTokenizerBase', 'MistralCommonBackend'), 'known processor mapping')
    mapping['tokenizer'] = ('PreTrainedTokenizerBase', None)
    try:
        processor = transformers.AutoProcessor.from_pretrained(str(path), local_files_only=True)
    finally:
        mapping['tokenizer'] = old
    size = dict(processor.image_processor.size)
    require(set(size) == {'shortest_edge', 'longest_edge'}, 'native processor size schema')
    size['longest_edge'] = PIXELS
    processor.image_processor.size = type(processor.image_processor.size)(**size)
    processor._benchmark_identity = processor_identity(processor, path)
    return processor


def processor_identity(processor, path):
    import transformers
    return dict(transformers=transformers.__version__, processor_class=type(processor).__name__,
                image_processor_class=type(processor.image_processor).__name__,
                assets={name: sha(Path(path) / name) for name in PROCESSOR_FILES},
                image_size=dict(processor.image_processor.size))


class BenchmarkModel(Model):
    def __init__(self, cfg):
        super().__init__(cfg)
        require(self.eos == [248044] and cfg['stop_token_ids'] == STOPS, 'explicit benchmark-only stopping extension')
        self.eos = list(STOPS)
        self.current_request = None

    def encode(self, images, prompt):
        self.reset_aux()
        require(self.current_request is not None and prompt == self.current_request['question'], 'literal registered public prompt')
        encoded, rendered, occurrences = encode_public(self.processor, self.current_request, images)
        self.last_input_binding = input_binding(encoded, rendered, occurrences)
        return {key: value.to('cuda:0', dtype=self.torch.float32) if value.is_floating_point()
                else value.to('cuda:0') for key, value in encoded.items()}


def prepare(project, root, index, phase, mappings=None, check_images=True):
    project, root = Path(project), Path(root)
    frozen = authenticate(project, root)
    require(frozen['source'].get('src/standard_benchmarks.py') == sha(Path(__file__)), 'current benchmark worker in source closure')
    cfg = read(root / 'config.json')
    profile = benchmark_profile(cfg['study'])
    require(cfg['schema'] == profile['schema'] and cfg['max_pixels'] == PIXELS
            and cfg['stop_token_ids'] == STOPS and cfg['token_caps'] == profile['caps']
            and cfg['thinking'] is False and cfg['do_sample'] is False
            and cfg['runtime_limit_seconds'] == profile['runtime']
            and cfg['solver_lr'] == cfg['proposer_lr'] == 2e-5, 'literal benchmark inference settings')
    layout_shards(cfg)
    for name in ('requests.json', 'endpoints.json', 'public_image_manifest.json'):
        require(sha(root / name) == cfg[name.replace('.json', '_sha256')], 'frozen input ' + name)
    rows, endpoints = read(root / 'requests.json'), read(root / 'endpoints.json')
    validate_requests(rows)
    require([x['endpoint'] for x in endpoints] == profile['endpoints'], 'all seven prospective states')
    worker = cfg['phase_workers'][phase][index]
    require(worker['worker'] == index, 'literal physical worker index')
    endpoint = endpoints[worker['endpoint_index']]
    maps = {} if mappings is None else dict(mappings)
    if cfg['study'] == SCALE_STUDY:
        scale_endpoint_panel(cfg, endpoints, maps)
        if not include_base(cfg): scale_base_metadata(cfg, maps)
    if endpoint['endpoint'] == 'base':
        require(endpoint['checkpoint'] is None, 'constructor-only base')
    else:
        require(sha(resolve(endpoint['checkpoint'], maps)) == endpoint['checkpoint_sha256'], 'admitted checkpoint bytes')
        admission = resolve(endpoint['checkpoint_admission'], maps)
        require(sha(admission) == endpoint['checkpoint_admission_sha256'], 'literal checkpoint admission')
        admitted = read(admission)
        key = 'workers' if cfg['study'] == SCALE_STUDY else 'new_workers'
        row = next(r for r in admitted[key] if r['worker'] == endpoint['source_worker'])
        require(admitted['status'] == 'PASS' and row['checkpoint_sha256'] == endpoint['checkpoint_sha256']
                and row['logical_steps']['solver'] == (cfg['milestone_step'] if cfg['study'] == SCALE_STUDY else 384)
                and row['roles']['solver']['role_state_sha256'] == endpoint['solver_role_sha256'], 'full admitted solver role')
    selected = rows_for(cfg, rows, worker, phase)
    if check_images:
        seen = set()
        for row in selected:
            key = (row['dataset'], tuple(im['image_sha256'] for im in row['images']))
            if key not in seen:
                images = load_images(cfg, row, maps)
                for image in images.values():
                    image.close()
                seen.add(key)
    return dict(cfg=cfg, worker=worker, endpoint=endpoint, rows=selected, mappings=maps,
                receipt=dict(status='PASS', worker=index, phase=phase, endpoint=worker['endpoint'],
                             requests=len(selected), model_calls=0, references_loaded=False))


def run(project, root, index, phase):
    project, root = Path(project), Path(root)
    started = time.monotonic()
    prepared = prepare(project, root, index, phase)
    cfg, worker, endpoint, rows = (prepared[k] for k in ('cfg', 'worker', 'endpoint', 'rows'))
    profile = benchmark_profile(cfg['study'])
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job.isascii() and job.isdigit() and int(job) > 0, 'allocated native job')
    out = root / phase / 'outputs' / str(index)
    out.mkdir(parents=True, exist_ok=False)
    identity = dict(schema=profile['schema'], study=cfg['study'], worker=index, phase=phase, endpoint=worker['endpoint'], job_id=job)
    model = None

    def guard():
        require(time.monotonic() - started < cfg['runtime_limit_seconds'][phase], 'finite worker guard')

    def live(stage, **fields):
        tmp = out / 'live.tmp'
        tmp.write_text(json.dumps(dict(identity, stage=stage, elapsed_seconds=time.monotonic() - started, **fields)))
        tmp.replace(out / 'live.json')

    try:
        live('loading')
        model = BenchmarkModel(cfg)
        if endpoint['checkpoint'] is not None:
            model.load_checkpoint(Path(endpoint['checkpoint']), role='solver')
        model.seed(cfg['generation_seed'])  # None below retains greedy generation.
        initial = {r: state_hash(model.capture_role(r)) for r in model.named}
        initial_roles = {r: state_hash(model.capture_role(r, include_rng=False)) for r in model.named}
        require(endpoint['endpoint'] == 'base' or state_hash(model.capture_role('solver', include_rng=False)) == endpoint['solver_role_sha256'], 'restored literal solver state')
        steps = dict(model.steps)
        versions = [(p, p._version) for p in model.model.parameters()]
        loading_seconds = time.monotonic() - started
        entry = dict(identity, worker_descriptor=worker, endpoint_descriptor=endpoint,
                     config_sha256=sha(root / 'config.json'), freeze_sha256=sha(root / 'freeze.json'),
                     requests_sha256=cfg['requests_sha256'], endpoints_sha256=cfg['endpoints_sha256'],
                     checkpoint_sha256=endpoint['checkpoint_sha256'], planned_indices=[r['global_index'] for r in rows],
                     initial_full_states=initial, initial_roles=initial_roles, logical_steps=steps, max_pixels=PIXELS, token_caps=profile['caps'],
                     stop_token_ids=STOPS, thinking=False, do_sample=False,
                     loading_seconds=loading_seconds,
                     processor_identity=processor_identity(model.processor, cfg['model']['path']),
                     device=dict(node=os.environ.get('SLURMD_NODENAME'), partition=os.environ.get('SLURM_JOB_PARTITION'),
                                 visible=os.environ.get('ROCR_VISIBLE_DEVICES'), count=model.torch.cuda.device_count(),
                                 total_memory_bytes=model.torch.cuda.get_device_properties(0).total_memory))
        save(out / 'entry.json', entry)
        with (out / 'records.jsonl').open('x', buffering=1) as stream:
            for position, row in enumerate(rows):
                guard()
                live('generation', position=position, total=len(rows), request_id=row['request_id'])
                require(all(p._version == v for p, v in versions), 'parameters unchanged before generation')
                request_started = time.monotonic()
                images = load_images(cfg, row, {})
                try:
                    model.torch.cuda.reset_peak_memory_stats()
                    model.current_request = row
                    raw = model.generation(images, row['question'], max_new_tokens=profile['caps'][row['dataset']], seed=None, role='solver')
                    record = dict(row, schema='standard-benchmark-generation-v1', worker=index, phase=phase,
                                  endpoint=worker['endpoint'], job_id=job, position=position, raw=raw,
                                  input_binding=model.last_input_binding,
                                  request_seconds=time.monotonic() - request_started,
                                  peak_memory_allocated_bytes=model.torch.cuda.max_memory_allocated(),
                                  peak_memory_reserved_bytes=model.torch.cuda.max_memory_reserved())
                    if cfg['study'] == SCALE_STUDY:
                        record.update(study=cfg['study'], milestone_step=0 if worker['endpoint'] == 'base' else cfg['milestone_step'])
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                finally:
                    for image in images.values():
                        image.close()
                require(all(p._version == v for p, v in versions), 'parameters unchanged after generation')
                live('generation_complete', completed=position + 1, total=len(rows))
        final = {r: state_hash(model.capture_role(r)) for r in model.named}
        require(final == initial and model.steps == steps and model.calls == dict(generation=len(rows), sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0), 'read-only full inference')
        authenticate(project, root)
        guard()
        save(out / 'complete.json', dict(entry, status='COMPLETE', request_count=len(rows),
             entry_sha256=sha(out / 'entry.json'), records_sha256=sha(out / 'records.jsonl'),
             final_full_states=final, calls=model.calls, elapsed_seconds=time.monotonic() - started,
             references_loaded=False, optimizer_updates=0, parameters_unchanged=True))
        live('complete', completed=len(rows), total=len(rows))
    except BaseException as exc:
        save(out / 'failure.json', dict(identity, status='FAILED', error=repr(exc), traceback=traceback.format_exc(),
                                       elapsed_seconds=time.monotonic() - started))
        raise


def terminal_accounting(native, phase, cfg):
    """Charge every full eight-GCD parent once, including idle allocated devices."""
    shards = layout_shards(cfg)
    require(phase in ('smoke', 'full'), 'declared accounting phase')
    count = 1 if phase == 'smoke' else shards
    seconds_cap = benchmark_profile(cfg['study'])['parent_wall'][phase]
    hours_cap = count * 8 * seconds_cap / 3600
    jobs = native['job_ids']
    require(len(jobs) == len(set(jobs)) == count and set(native['terminal_jobs']) == set(jobs), 'exact complete phase parents')
    seconds = 0
    for job in jobs:
        p = native['terminal_jobs'][job]
        require(p['state'] == 'COMPLETED' and p['exit_code'] == '0:0' and p['off_queue'] is True
                and p['gcds'] == 8 and type(p['parent_elapsed_seconds']) is int
                and 0 < p['parent_elapsed_seconds'] <= seconds_cap, 'successful bounded parent')
        require(set(p['numeric_model_steps']) == {job + '.0'}, 'one collective step per parent')
        step = p['numeric_model_steps'][job + '.0']
        allocated = [int(x.split('=', 1)[1]) for x in step['alloc_tres'].split(',')
                     if x.split('=', 1)[0] in ('gres/gpu', 'gres/gpu:mi250')]
        require(step['state'] == 'COMPLETED' and step['exit_code'] == '0:0'
                and 0 < step['elapsed_seconds'] <= p['parent_elapsed_seconds']
                and allocated and all(v == 8 for v in allocated), 'successful eight-GCD collective step')
        seconds += 8 * p['parent_elapsed_seconds']
    cost = seconds / 3600
    require(math.isfinite(native['allocated_gcd_hours'])
            and abs(native['allocated_gcd_hours'] - cost) < 1e-10 and cost <= hours_cap, 'literal parent-only phase cost')
    return cost


def admit_standard_benchmarks(project, root, phase, native, processor, mappings=None):
    """Complete native token/input/state admission before any reference release.

    The caller supplies a pinned local processor with the declared image cap.
    No labels or scoring implementation are imported. CPU input reconstruction
    is cached across endpoints, retaining every physical generation.
    """
    project, root = Path(project), Path(root)
    frozen = authenticate(project, root)
    cfg = read(root / 'config.json')
    profile = benchmark_profile(cfg['study'])
    rows, endpoints = read(root / 'requests.json'), read(root / 'endpoints.json')
    validate_requests(rows)
    shards = layout_shards(cfg)
    with_base = include_base(cfg); width = 7 if with_base else 6
    expected_workers = workers(phase, shards, study=cfg['study'], with_base=with_base)
    require(native == read(root / phase / 'native_admission.json')
            and native['schema'] == profile['schema'].replace('-v1', '-native-admission-v1')
            and native['phase'] == phase and native['status'] == 'PASS'
            and native['owned_off_queue'] is True and native['references_loaded'] is False
            and native['complete_workers'] == len(expected_workers)
            and native['config_sha256'] == sha(root / 'config.json')
            and native['source_freeze_sha256'] == sha(root / 'freeze.json')
            and native['requests_sha256'] == sha(root / 'requests.json') == cfg['requests_sha256']
            and native['endpoints_sha256'] == sha(root / 'endpoints.json') == cfg['endpoints_sha256'],
            'literal complete phase native admission and public inputs')
    cost = terminal_accounting(native, phase, cfg)
    mapping = {} if mappings is None else dict(mappings)
    require(int(processor.image_processor.size['longest_edge']) == PIXELS, 'same CPU processor image cap')
    identity = processor._benchmark_identity
    require(identity['transformers'] == '5.12.1' and identity['image_size'] == dict(processor.image_processor.size), 'qualified independent CPU processor')
    jobs = native['worker_job_ids']
    require(set(jobs) == {str(i) for i in range(len(expected_workers))}
            and set(jobs.values()) == set(native['job_ids']), 'complete worker ownership')
    for shard in range(1 if phase == 'smoke' else shards):
        require(len({jobs[str(width * shard + i)] for i in range(width)}) == 1, 'all physical workers share declared parent')
    expected_artifacts = {f'{phase}/outputs/{i}/{name}' for i in range(len(expected_workers))
                          for name in ('entry.json', 'records.jsonl', 'complete.json', 'live.json')}
    require(set(native['artifact_sha256']) == expected_artifacts, 'all phase artifacts exactly once')
    for rel, h in native['artifact_sha256'].items():
        require(sha(root / rel) == h, 'immutable complete native artifact')
    cells = {name: [] for name in profile['endpoints']}
    bindings, checks = {}, 0
    for worker in expected_workers:
        index, endpoint = worker['worker'], endpoints[worker['endpoint_index']]
        prepared = prepare(project, root, index, phase, mapping, check_images=False)
        selected = prepared['rows']
        out = root / phase / 'outputs' / str(index)
        entry, complete, live = (read(out / n) for n in ('entry.json', 'complete.json', 'live.json'))
        for value in (entry, complete, live):
            require(value['schema'] == profile['schema'] and value['study'] == cfg['study'] and value['worker'] == index
                    and value['endpoint'] == worker['endpoint'] and value['phase'] == phase
                    and value['job_id'] == jobs[str(index)], 'all capsule ownership fields')
        require(entry['worker_descriptor'] == worker and entry['endpoint_descriptor'] == endpoint
                and entry['config_sha256'] == native['config_sha256']
                and entry['freeze_sha256'] == native['source_freeze_sha256']
                and entry['requests_sha256'] == native['requests_sha256']
                and entry['endpoints_sha256'] == native['endpoints_sha256']
                and entry['planned_indices'] == [r['global_index'] for r in selected]
                and entry['max_pixels'] == PIXELS and entry['token_caps'] == profile['caps']
                and entry['stop_token_ids'] == STOPS and entry['thinking'] is False
                and entry['do_sample'] is False and entry['processor_identity'] == identity,
                'exact public/native request contract and processor assets/version')
        if endpoint['checkpoint'] is not None:
            require(entry['checkpoint_sha256'] == endpoint['checkpoint_sha256']
                    and entry['logical_steps']['solver'] == (cfg['milestone_step'] if cfg['study'] == SCALE_STUDY else 384)
                    and (cfg['study'] != SCALE_STUDY or entry['logical_steps']['proposer'] == 0)
                    and entry['initial_roles']['solver'] == endpoint['solver_role_sha256'], 'admitted solver installed')
        else:
            require(entry['checkpoint_sha256'] is None and entry['logical_steps'] == dict(solver=0, proposer=0), 'constructor-only base')
        require(complete['status'] == 'COMPLETE' and complete['entry_sha256'] == sha(out / 'entry.json')
                and complete['records_sha256'] == sha(out / 'records.jsonl')
                and complete['request_count'] == len(selected) and complete['parameters_unchanged'] is True
                and complete['final_full_states'] == complete['initial_full_states'] == entry['initial_full_states']
                and complete['logical_steps'] == entry['logical_steps']
                and complete['calls'] == dict(generation=len(selected), sequence=0, backward=0, solver_optimizer=0, proposer_optimizer=0)
                and live['stage'] == 'complete' and live['completed'] == len(selected)
                and live['total'] == len(selected), 'complete immutable no-update stream')
        device = entry['device']
        require(device['node'] and device['partition'] == 'standard-g' and device['count'] == 1
                and device['visible'] is not None, 'native allocated device identity')
        actual_count = 0
        with (out / 'records.jsonl').open() as stream:
            for position, line in enumerate(stream):
                require(position < len(selected), 'no extra generation')
                value, request = json.loads(line), selected[position]
                require(all(value[k] == request[k] for k in ROW_KEYS)
                        and value['schema'] == 'standard-benchmark-generation-v1'
                        and value['worker'] == index and value['phase'] == phase
                        and value['endpoint'] == worker['endpoint'] and value['job_id'] == jobs[str(index)]
                        and value['position'] == position, 'one literal ordered generation')
                if cfg['study'] == SCALE_STUDY:
                    require(value['study'] == SCALE_STUDY and value['milestone_step'] == (0 if worker['endpoint'] == 'base' else cfg['milestone_step']),
                            'one literal scaling milestone per panel')
                raw = value['raw']
                ids = raw['token_ids']
                require(0 < len(ids) <= profile['caps'][request['dataset']]
                        and all(type(t) is int and 0 <= t < 248320 for t in ids)
                        and not any(t in STOPS for t in ids[:-1])
                        and raw['terminated'] == (ids[-1] in STOPS)
                        and raw['seed'] is None and raw['role'] == 'solver'
                        and raw['max_new_tokens'] == profile['caps'][request['dataset']]
                        and raw['processed_scores_equal_raw'] is True
                        and len(raw['token_logprobs']) == len(ids)
                        and all(math.isfinite(v) and v <= 1e-6 for v in raw['token_logprobs']), 'unaltered greedy token record')
                require(raw['text'] == processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), 'literal native decode replay')
                gid = request['global_index']
                if gid not in bindings:
                    images = load_images(cfg, request, mapping)
                    try:
                        encoded, rendered, occurrences = encode_public(processor, request, images)
                        bindings[gid] = input_binding(encoded, rendered, occurrences)
                    finally:
                        for image in images.values():
                            image.close()
                require(value['input_binding'] == bindings[gid]
                        and raw['prompt_tokens'] == len(bindings[gid]['input_ids']), 'complete native processor/input replay')
                cells[worker['endpoint']].append(value)
                actual_count += 1
                checks += 1
        require(actual_count == len(selected), 'no missing native generation')
    total = width * (7045 if phase == 'full' else len(cfg['smoke_request_indices']))
    require(checks == native['total_generations'] == total, 'all new phase responses retained before base reuse')
    if not with_base:
        reused = load_scale_base(cfg, mapping, identity)
        cells['base'] = reused if phase == 'full' else [reused[i] for i in cfg['smoke_request_indices']]
    for endpoint, values in cells.items():
        values.sort(key=lambda r: r['global_index'])
        expected = rows if phase == 'full' else [rows[i] for i in cfg['smoke_request_indices']]
        require([v['global_index'] for v in values] == [r['global_index'] for r in expected], 'complete endpoint population')
    authenticate(project, root)
    for rel, h in native['artifact_sha256'].items():
        require(sha(root / rel) == h, 'native bytes unchanged after full replay')
    receipt = dict(schema=profile['schema'].replace('-v1', '-evaluation-admission-v1'), status='PASS', phase=phase,
        source_sha256=frozen['source'], input_sha256=frozen['run'], native_admission_sha256=sha(root / phase / 'native_admission.json'),
        complete_workers=len(expected_workers), endpoints=profile['endpoints'], generations=total,
        input_and_output_token_replays=checks, unique_public_processor_replays=len(bindings),
        allocated_gcd_hours=cost, references_loaded=False, model_calls=0, optimizer_updates=0)
    if cfg['study'] == SCALE_STUDY:
        receipt.update(logical_generations=7*(7045 if phase == 'full' else len(cfg['smoke_request_indices'])),
                       base_reuse=cfg.get('base_reuse'), processor_identity=identity, milestone_step=cfg['milestone_step'])
    return cells, receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--project', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--worker', type=int, required=True)
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare(args.project, args.root, args.worker, args.phase)['receipt'], sort_keys=True))
    else:
        run(args.project, args.root, args.worker, args.phase)
