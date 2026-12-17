"""Fixed-panel, reference-isolated standard benchmark scoring.

Call only after complete native admission and explicit reference release. This
module opens pinned public evaluator *source*, never reference files, predictions,
checkpoints, or models. Headline evaluators receive raw decoded text regardless
of termination; only the named MMMU sensitivity requires completed decoding.
"""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np


SCHEMA = 'natural-standard-benchmark-analysis-v1'
SEEDS = (2026092012, 2026092013, 2026092014)
ENDPOINTS = ('base', *(f'p128_{s}' for s in SEEDS), *(f'p0_{s}' for s in SEEDS))
ORIGINAL_PROFILE = 'natural-standard-benchmarks-20260921-001'
SCALE_PROFILE = 'natural-conjunction-scale-benchmarks-20260922-001'
SCALE_ENDPOINTS = ('base', *(f'learned_{s}' for s in SEEDS), *(f'frozen_{s}' for s in SEEDS))
COUNTS = {'mmmu': 900, 'aokvqa': 1145, 'textvqa': 5000}
BOOTSTRAP_SEED = 2026092181
BOOTSTRAP_REPLICATES = 10000
EOS_IDS = (248044, 248046)
OFFICIAL_SOURCES = {
    'mmmu': {
        'sha256': 'cc1a89b4a27f697702d340bc6a7578b5237135754ddaa9ef105239a3d9847367',
        'bytes': 8992,
        'url': 'https://raw.githubusercontent.com/MMMU-Benchmark/MMMU/aa9b70da92c2825b3d544d1a11b36856bd92f6c3/mmmu/utils/eval_utils.py',
    },
    'aokvqa': {
        'sha256': '7234655c05764a554c9c5a592cfa069e4469d1a0db5d0b2361b5d4f1eb372b76',
        'bytes': 2955,
        'url': 'https://raw.githubusercontent.com/allenai/aokvqa/42e8c44ff40d13cf272776a3197365f582137772/evaluation/eval_predictions.py',
    },
    'textvqa': {
        'sha256': 'e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a',
        'bytes': 10236,
        'url': 'https://raw.githubusercontent.com/facebookresearch/mmf/2dc099af7ce267561e4c2ae033c27eb36be5b3ea/mmf/utils/m4c_evaluators.py',
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def benchmark_profile(profile=ORIGINAL_PROFILE):
    require(profile in (ORIGINAL_PROFILE, SCALE_PROFILE), 'explicit benchmark scoring profile')
    return (SCALE_ENDPOINTS, ('learned', 'frozen'), 2048) if profile == SCALE_PROFILE else (ENDPOINTS, ('p128', 'p0'), 512)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class UnparsedMultipleChoice(Exception):
    """The unchanged official parser reached its random fallback branch."""


class ParserRandom:
    def __init__(self, seed):
        self.generator = random.Random(seed) if seed is not None else None
        self.calls = 0

    def choice(self, choices):
        self.calls += 1
        if self.generator is None:
            raise UnparsedMultipleChoice()
        return self.generator.choice(choices)


def load_official_sources(paths):
    """Authenticate public source before executing only its evaluator definitions.

    Module-level seeding, dataset imports, CLI code, and unrelated evaluators are
    excluded. The selected function/class bodies retain their literal ASTs.
    """
    require(set(paths) == set(OFFICIAL_SOURCES), 'all three official source paths')
    trees = {}
    for domain, spec in OFFICIAL_SOURCES.items():
        payload = Path(paths[domain]).read_bytes()
        require(len(payload) == spec['bytes'] and
                hashlib.sha256(payload).hexdigest() == spec['sha256'],
                f'official {domain} source bytes')
        tree = ast.parse(payload.decode(), filename=str(paths[domain]))
        if domain == 'textvqa':
            keep = {'EvalAIAnswerProcessor', 'TextVQAAccuracyEvaluator'}
            nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in keep]
            require({n.name for n in nodes} == keep, 'official TextVQA definitions')
        elif domain == 'aokvqa':
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'eval_aokvqa']
            require(len(nodes) == 1, 'official AOKVQA definition')
        else:
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        trees[domain] = compile(ast.Module(body=nodes, type_ignores=[]),
                                str(paths[domain]), 'exec')
    return trees


def evaluator_namespace(code, parser_random=None):
    env = {'re': re, 'np': np, 'Dict': dict, 'random': parser_random}
    exec(code, env)
    return env


def rgb_components(rows):
    """Connected components of requests sharing any decoded-RGB image.

    Component construction precedes eligibility masking. Thus an excluded AOK
    request can neither remove a source cluster nor split a shared-image cluster.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        require(row['images'], 'at least one image per request')
        for item in row['images']:
            rgb = item['image_rgb_sha256']
            require(isinstance(rgb, str) and re.fullmatch('[0-9a-f]{64}', rgb),
                    'decoded-RGB SHA256')
            if rgb in seen:
                a, b = find(i), find(seen[rgb])
                parent[max(a, b)] = min(a, b)
            else:
                seen[rgb] = i
    roots = [find(i) for i in range(len(rows))]
    labels = {root: min(rows[i]['request_id'] for i, r in enumerate(roots) if r == root)
              for root in set(roots)}
    names = sorted(labels.values())
    index = {label: i for i, label in enumerate(names)}
    return np.asarray([index[labels[root]] for root in roots], dtype=np.int64), names


def statistic_values(endpoint_scores, *, profile=ORIGINAL_PROFILE):
    """Fixed-fit means within question, then paired differences; never seed resampling."""
    a = np.asarray(endpoint_scores, dtype=np.float64)
    endpoints, (first_name, second_name), _ = benchmark_profile(profile)
    require(a.ndim == 2 and a.shape[1] == len(endpoints), 'seven endpoint score columns')
    first, second = a[:, 1:4].mean(axis=1), a[:, 4:7].mean(axis=1)
    names = [f'endpoint/{name}' for name in endpoints]
    columns = [a[:, i] for i in range(len(endpoints))]
    contrasts = (f'{first_name}_minus_{second_name}', f'{first_name}_minus_base', f'{second_name}_minus_base')
    names += [f'pooled/{name}' for name in contrasts]
    columns += [first - second, first - a[:, 0], second - a[:, 0]]
    for i, seed in enumerate(SEEDS):
        names += [f'per_seed/{seed}/{name}' for name in contrasts]
        columns += [a[:, i + 1] - a[:, i + 4], a[:, i + 1] - a[:, 0],
                    a[:, i + 4] - a[:, 0]]
    return names, np.column_stack(columns)


def paired_cluster_statistics(scores_by_metric, eligible, cluster_indices, *,
                              replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
                              profile=ORIGINAL_PROFILE):
    """Shared PCG64 draws for every metric/endpoint/contrast within a benchmark.

    Sample all source components with replacement. Sum eligible row credits and
    eligible counts, then divide. Undefined replicates are retained as a count
    and excluded from percentiles; no redraw is permitted.
    """
    eligible = np.asarray(eligible, dtype=bool)
    cluster_indices = np.asarray(cluster_indices, dtype=np.int64)
    require(eligible.ndim == cluster_indices.ndim == 1 and
            eligible.shape == cluster_indices.shape and len(eligible) > 0,
            'bootstrap row and cluster shapes')
    require(eligible.any(), 'at least one eligible request')
    unique = np.unique(cluster_indices)
    require(np.array_equal(unique, np.arange(len(unique))), 'contiguous source clusters')
    require(type(replicates) is int and replicates > 0, 'positive replicate count')
    metrics = list(scores_by_metric)
    endpoints, _, _ = benchmark_profile(profile)
    require(metrics, 'at least one metric')
    matrices = []
    for metric in metrics:
        a = np.asarray(scores_by_metric[metric], dtype=np.float64)
        require(a.shape == (len(eligible), len(endpoints)) and np.isfinite(a).all()
                and ((a >= 0) & (a <= 1)).all(), 'finite bounded endpoint credits')
        names, values = statistic_values(a, profile=profile)
        matrices.append(values)
    values = np.column_stack(matrices)
    cluster_sums = np.zeros((len(unique), values.shape[1]), dtype=np.float64)
    np.add.at(cluster_sums, cluster_indices, values * eligible[:, None])
    counts = np.bincount(cluster_indices, weights=eligible, minlength=len(unique))
    boot = np.full((replicates, values.shape[1]), np.nan)
    rng = np.random.Generator(np.random.PCG64(seed))
    undefined = 0
    for start in range(0, replicates, 32):
        size = min(32, replicates - start)
        draws = rng.integers(0, len(unique), size=(size, len(unique)))
        denominators = counts[draws].sum(axis=1)
        valid = denominators > 0
        undefined += int((~valid).sum())
        totals = cluster_sums[draws].sum(axis=1)
        boot[start:start + size][valid] = totals[valid] / denominators[valid, None]
    point = values[eligible].mean(axis=0)
    output = {}
    for mi, metric in enumerate(metrics):
        summaries = {}
        for si, name in enumerate(names):
            col = mi * len(names) + si
            valid_values = boot[:, col][np.isfinite(boot[:, col])]
            ci = (np.quantile(valid_values, [.025, .975], method='linear').tolist()
                  if len(valid_values) else [None, None])
            summaries[name] = {'estimate': float(point[col]), 'ci95': ci,
                               'unit': 'fraction_difference' if '_minus_' in name else 'accuracy_fraction'}
        output[metric] = summaries
    return {'statistics': output, 'replicates': replicates, 'seed': seed,
            'rng': 'numpy.Generator(PCG64)', 'sampling': 'source_RGB_components_with_replacement',
            'aggregation': 'eligible_row_weighted_ratio_of_sums', 'percentile_method': 'linear',
            'eligible_requests': int(eligible.sum()), 'requests': len(eligible),
            'source_components': len(unique), 'eligible_components': int((counts > 0).sum()),
            'zero_denominator_replicates': undefined, 'redraws': 0,
            'fixed_fit_average_before_resampling': True, 'seed_resampling': False}


def _validate_native_cells(cells, *, profile=ORIGINAL_PROFILE, milestone_step=None):
    endpoints, _, mmmu_cap = benchmark_profile(profile)
    if profile == SCALE_PROFILE:
        require(type(milestone_step) is int and milestone_step in (500, 1000, 2500, 5000),
                'one explicit scaling solver milestone')
    else:
        require(milestone_step is None, 'original panel has no scaling milestone')
    require(set(cells) == set(endpoints), 'fixed seven endpoint identities')
    total = sum(COUNTS.values())
    template = {}
    result = {domain: {} for domain in COUNTS}
    for endpoint in endpoints:
        rows = cells[endpoint]
        require(len(rows) == total, 'complete 7045 requests per endpoint')
        require([row['global_index'] for row in rows] == list(range(total)), 'native global order')
        require(len({row['request_id'] for row in rows}) == total, 'unique request IDs')
        for domain, count in COUNTS.items():
            selected = [row for row in rows if row['dataset'] == domain]
            require(len(selected) == count and sorted(row['index'] for row in selected) == list(range(count)),
                    f'complete {domain} indices')
            selected.sort(key=lambda row: row['request_id'])
            require(all(row['request_id'].startswith(domain + ':') for row in selected), 'request namespace')
            for row in selected:
                require(row['schema'] == 'standard-benchmark-generation-v1' and row['endpoint'] == endpoint,
                        'native schema and endpoint')
                if profile == SCALE_PROFILE:
                    require(row['study'] == SCALE_PROFILE and row['milestone_step'] == (0 if endpoint == 'base' else milestone_step),
                            'admitted row belongs to the declared scaling panel')
                require(isinstance(row['question'], str) and bool(row['question']), 'literal question')
                signature = {key: row[key] for key in ('dataset', 'global_index', 'index', 'request_id', 'question', 'images')}
                if endpoint == 'base':
                    template[row['request_id']] = signature
                else:
                    require(signature == template[row['request_id']], 'identical questions/images/order across endpoints')
                raw = row['raw']
                require(isinstance(raw['text'], str) and type(raw['terminated']) is bool,
                        'raw decoded text and completion flag')
                ids, logps = raw['token_ids'], raw['token_logprobs']
                cap = mmmu_cap if domain == 'mmmu' else 64
                require(type(raw['max_new_tokens']) is int and raw['max_new_tokens'] == cap,
                        'fixed benchmark token cap')
                require(isinstance(ids, list) and isinstance(logps, list) and len(ids) == len(logps)
                        and len(ids) <= cap and all(type(t) is int and t >= 0 for t in ids), 'raw generation lengths')
                require(all(isinstance(v, (int, float)) and np.isfinite(v) and v <= 1e-5 for v in logps),
                        'finite native token log probabilities')
                require(raw['terminated'] == bool(ids and ids[-1] in EOS_IDS)
                        and not any(t in EOS_IDS for t in ids[:-1]), 'both EOS completion semantics')
                require(raw['seed'] is None and raw['role'] == 'solver' and raw['processed_scores_equal_raw'] is True,
                        'greedy solver raw scores')
            result[domain][endpoint] = selected
    return result


def _reference_rows(domain, refs, rows):
    require(isinstance(refs, list) and len(refs) == COUNTS[domain], 'full reference population')
    by_id = {r['request_id']: r for r in refs}
    require(len(by_id) == len(refs) and set(by_id) == {r['request_id'] for r in rows}, 'reference request bijection')
    ordered = [by_id[row['request_id']] for row in rows]
    if domain == 'mmmu':
        require(Counter(r['question_type'] for r in ordered) == {'multiple-choice': 847, 'open': 53},
                'complete MMMU mixed population')
        for r in ordered:
            gold = r['answer']
            require((isinstance(gold, str) and bool(gold)) or
                    (isinstance(gold, list) and bool(gold) and all(isinstance(a, str) and bool(a) for a in gold)),
                    'MMMU official answer types')
            if r['question_type'] == 'multiple-choice':
                require(isinstance(r['options'], list) and 2 <= len(r['options']) <= 26
                        and all(isinstance(o, str) and bool(o) for o in r['options']), 'MMMU choice options')
                choices = set(chr(65 + i) for i in range(len(r['options'])))
                require(set(gold if isinstance(gold, list) else [gold]) <= choices, 'MMMU answer choice range')
    else:
        key = 'direct_answers' if domain == 'aokvqa' else 'answers'
        for r in ordered:
            require(isinstance(r[key], list) and bool(r[key]) and all(isinstance(a, str) for a in r[key]),
                    'official answer list')
            if domain == 'textvqa':
                require(len(r[key]) == 10, 'TextVQA ten annotator positions')
            else:
                require(type(r['difficult_direct_answer']) is bool, 'literal AOK difficulty flag')
        if domain == 'aokvqa':
            require(sum(not r['difficult_direct_answer'] for r in ordered) == 1075, 'AOK eligible 1075')
    return ordered


def score_standard_benchmarks(cells, references, official_source_paths, *,
                              profile=ORIGINAL_PROFILE, milestone_step=None):
    """Score the complete fixed panel; reference I/O authorization is the caller's job.

    ``cells[endpoint]`` contains the admitted native rows in global-index order.
    ``references[dataset]`` contains full released lists keyed by request_id.
    Public evaluator paths have keys mmmu/aokvqa/textvqa. The explicit scaling
    profile changes arm names and the MMMU cap together, and requires one native
    milestone. Counts, bootstrap, parser seed, termination and metrics stay fixed.
    """
    codes = load_official_sources(official_source_paths)
    require(set(references) == set(COUNTS), 'exact released benchmark reference domains')
    endpoints, _, _ = benchmark_profile(profile)
    native = _validate_native_cells(cells, profile=profile, milestone_step=milestone_step)
    text_env = evaluator_namespace(codes['textvqa'])
    text_evaluator = text_env['TextVQAAccuracyEvaluator']()
    normalizer = text_evaluator.answer_processor
    normalizer.NUMBER_MAP = normalizer.NUMBER_MAP.copy()
    aok_eval = evaluator_namespace(codes['aokvqa'])['eval_aokvqa']
    domains = {}
    for domain in COUNTS:
        rows = native[domain]['base']
        refs = _reference_rows(domain, references[domain], rows)
        clusters, cluster_names = rgb_components(rows)
        eligible = np.asarray([not r['difficult_direct_answer'] if domain == 'aokvqa' else True for r in refs])
        metric_names = ({'mmmu': ['official_mixed_accuracy', 'strict_completed_no_fallback_accuracy'],
                         'aokvqa': ['official_literal_direct_answer', 'vqa_normalized_direct_answer'],
                         'textvqa': ['official_vqa_consensus']}[domain])
        scores = {metric: np.zeros((len(rows), len(endpoints))) for metric in metric_names}
        diagnostics, parse_records = {}, {}
        if domain == 'textvqa':
            answer_scores = [text_evaluator._compute_answer_scores(r['answers']) for r in refs]
        for ei, endpoint in enumerate(endpoints):
            endpoint_rows = native[domain][endpoint]
            rng, strict_rng = ParserRandom(42), ParserRandom(None)
            official = evaluator_namespace(codes['mmmu'], rng) if domain == 'mmmu' else None
            strict = evaluator_namespace(codes['mmmu'], strict_rng) if domain == 'mmmu' else None
            parsed_rows = []
            for i, (row, ref) in enumerate(zip(endpoint_rows, refs)):
                raw = row['raw']
                response = raw['text']
                if domain == 'mmmu':
                    fallback_before = rng.calls
                    if ref['question_type'] == 'multiple-choice':
                        choices = [chr(65 + j) for j in range(len(ref['options']))]
                        mapping = dict(zip(choices, ref['options']))
                        pred = official['parse_multi_choice_response'](response, choices, mapping)
                        score = official['eval_multi_choice'](ref['answer'], pred)
                        try:
                            strict_pred = strict['parse_multi_choice_response'](response, choices, mapping)
                            strict_score = strict['eval_multi_choice'](ref['answer'], strict_pred)
                            parsed = True
                        except UnparsedMultipleChoice:
                            strict_score, parsed = False, False
                        parsed_value = pred
                    else:
                        pred = official['parse_open_response'](response)
                        score = official['eval_open'](ref['answer'], pred)
                        parsed = bool(response.strip()) and any(not isinstance(v, str) or bool(v.strip()) for v in pred)
                        strict_score = score
                        # set iteration order has no effect on official membership scoring.
                        parsed_value = [({'nonfinite_official_float': repr(v)}
                                         if isinstance(v, float) and not np.isfinite(v) else v)
                                        for v in sorted(pred, key=lambda v: (type(v).__name__, str(v)))]
                    scores[metric_names[0]][i, ei] = float(score)
                    scores[metric_names[1]][i, ei] = float(raw['terminated'] and bool(response.strip())
                                                               and parsed and strict_score)
                    parsed_rows.append({'request_id': row['request_id'], 'parsed': parsed_value,
                                        'fallback': rng.calls != fallback_before, 'strict_parsed': parsed})
                elif domain == 'aokvqa':
                    answers = ref['direct_answers']
                    scores[metric_names[0]][i, ei] = min(sum(response == a for a in answers) / 3., 1.)
                    normalized = normalizer(response)
                    scores[metric_names[1]][i, ei] = min(sum(normalized == normalizer(a) for a in answers) / 3., 1.)
                else:
                    scores[metric_names[0]][i, ei] = answer_scores[i].get(normalizer(response), 0.)
            diag = {'empty_raw': sum(not r['raw']['text'].strip() for r in endpoint_rows),
                    'terminated': sum(r['raw']['terminated'] for r in endpoint_rows),
                    'unterminated': sum(not r['raw']['terminated'] for r in endpoint_rows),
                    'at_token_cap': sum(len(r['raw']['token_ids']) == r['raw']['max_new_tokens'] for r in endpoint_rows),
                    'unterminated_at_token_cap': sum(not r['raw']['terminated'] and len(r['raw']['token_ids']) == r['raw']['max_new_tokens'] for r in endpoint_rows)}
            if domain == 'mmmu':
                diag.update(official_random_fallbacks=rng.calls, parser_seed=42,
                            canonical_order='lexicographic_request_id', strict_unparsed=strict_rng.calls)
                diag['official_by_type'] = {
                    kind: {'requests': sum(r['question_type'] == kind for r in refs),
                           'estimate': float(scores[metric_names[0]][[r['question_type'] == kind for r in refs], ei].mean())}
                    for kind in ('multiple-choice', 'open')}
                parse_records[endpoint] = parsed_rows
            elif domain == 'aokvqa':
                official_data = [{'question_id': r['request_id'], 'difficult_direct_answer': r['difficult_direct_answer'],
                                  'choices': [], 'direct_answers': r['direct_answers']} for r in refs]
                official_preds = {r['request_id']: r['raw']['text'] for r in endpoint_rows}
                oracle = aok_eval(official_data, official_preds, multiple_choice=False, strict=True) / 100.
                require(abs(oracle - float(scores[metric_names[0]][eligible, ei].mean())) <= 1e-12,
                        'literal official AOK aggregate agreement')
            diagnostics[endpoint] = diag
        domains[domain] = {
            'headline': metric_names[0], 'sensitivity_metrics': metric_names[1:],
            'headline_uses_raw_text_regardless_termination': True,
            'reference_payload_digest': digest(refs),
            'public_request_payload_digest': digest([{k: r[k] for k in ('request_id', 'question', 'images', 'index', 'global_index')} for r in rows]),
            'request_ids': [r['request_id'] for r in rows], 'native_indices': [r['index'] for r in rows],
            'component_names': cluster_names, 'component_indices': clusters.tolist(),
            'eligible': eligible.tolist(), 'endpoint_order': list(endpoints),
            'credits': {metric: a.tolist() for metric, a in scores.items()},
            'readout': paired_cluster_statistics(scores, eligible, clusters, profile=profile),
            'diagnostics': diagnostics,
        }
        if parse_records:
            domains[domain]['parsing'] = parse_records
    output = {'schema': SCHEMA, 'status': 'COMPLETE_DESCRIPTIVE',
            'endpoint_order': list(endpoints), 'seeds': list(SEEDS), 'new_generations': 49315,
            'official_sources': OFFICIAL_SOURCES, 'datasets': domains,
            'decision': None, 'joint_acceptance_gate': False, 'cross_benchmark_aggregate': None,
            'scope': 'previously_exposed_development; uncertainty_conditional_on_fixed_three_fits',
            'labels_used_in_training_or_selection': False}
    if profile == SCALE_PROFILE:
        output.update(schema='natural-conjunction-scale-benchmark-analysis-v1',
                      study=profile, milestone_step=milestone_step,
                      new_generations=49315 if milestone_step == 500 else 42270,
                      reused_base_generations=0 if milestone_step == 500 else 7045,
                      logical_generations=49315, base_solver_step=0,
                      token_caps=dict(mmmu=2048, aokvqa=64, textvqa=64))
    return output
