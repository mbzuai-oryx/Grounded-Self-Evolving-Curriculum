#!/usr/bin/env python3
"""Build a curriculum v2 teaching bank from the campaign's frozen detector facts.

The campaign bank (runs/natural_conjunction_scale_20260922_001/bank.json) holds
RT-DETRv2 facts (score >= 0.85) for 7,168 COCO photographs: 4,096 unlabeled2017
training photos, 1,024 unlabeled2017 probe photos and 2,048 val2017 evaluation
photos.  This builder recompiles questions on the training and probe photos
under the requested families and writes one bank for src/curriculum_train.py:

  conjunction   the released grammar (four direction pairs, margin 0.01)
  multiplicity  a category with at least k in {2,3} pairwise separated instances,
                optionally within the upper/lower image half (monotone support)
  count         exact separated-instance count; NOT certifiable from the retained
                facts (24.5% wrong against COCO, src/component_error.py), kept for
                a future detector with sub-threshold scores and off by default
  depth         which of two categories is closer to the camera, from a separate
                depth-facts file {image_id: {fact_id: nearness}}; requires its own
                error audit before use

Selection is by hash order under a new namespace, never by outcome.  Evaluation
photos are never included.  The 64 original probe addresses are kept as the
fixed probe set so the paired credit stays comparable with the campaign.

Run: python3 -m src.curriculum_bank OUT.json [--families conjunction,multiplicity]
        [--train-images all|256] [--menu-size 4] [--probe-pool 512] [--anchors 256]
"""
import argparse
import hashlib
import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path

from . import natural_evidence as ev
from .curriculum_train import ANCHOR_PROMPT, BANK_SCHEMA, validate_bank
from .verified_train import require, sha

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/natural_conjunction_scale_20260922_001'
NAMESPACE = 'natural-curriculum-v2'
FAMILIES = ('conjunction', 'multiplicity', 'count', 'depth')


def order(seed, role, *identities):
    key = '|'.join((NAMESPACE, str(seed), role, *map(str, identities)))
    return hashlib.sha256(key.encode()).hexdigest(), tuple(map(str, identities))


def compile_tasks(row, vocab, contract, families, depth_facts, count_threshold, depth_ratio):
    """Every supported question of the requested families on one photograph."""
    facts = row['facts']; tasks = []
    common = dict(threshold=contract['threshold'], margin=contract['margin'], max_detections=contract['max_detections'])
    if 'conjunction' in families:
        for t in ev.enumerate_conjunction_queries(facts, vocab, **common, direction_pairs=[tuple(p) for p in contract['direction_pairs']]):
            tasks.append(dict(t, family='conjunction', answer_vocabulary=list(vocab)))
    if 'multiplicity' in families:
        for k in (2, 3):
            for region in ('any', 'upper', 'lower'):
                query = ev.Query(k, region, None, None)
                support = ev.certificates(query, facts, vocab, **common)
                if support:
                    tasks.append(dict(query_key=f'multiplicity-v1:[{k},"{region}"]', query=dict(min_instances=k, region=region),
                                      question=ev.question(query, vocab), answers=list(support),
                                      certificates={a: [dict(subject_ids=list(w.subject_ids)) for w in ws] for a, ws in support.items()},
                                      family='multiplicity', answer_vocabulary=list(vocab)))
    if 'count' in families:
        for t in ev.enumerate_count_queries(facts, vocab, threshold=count_threshold, margin=contract['margin'], max_detections=contract['max_detections']):
            tasks.append(dict(t, family='count'))
    if 'depth' in families and row['image_id'] in depth_facts:
        for t in ev.enumerate_depth_queries(facts, depth_facts[row['image_id']], vocab, **common, depth_ratio=depth_ratio):
            tasks.append(dict(t, family='depth'))
    for t in tasks:
        t['task_id'] = t['query_key']; t['image_id'] = row['image_id']; t['admitted_answers'] = deepcopy(t['answers'])
    require(len({t['task_id'] for t in tasks}) == len(tasks), 'unique task identities per photograph')
    return tasks


def menu_for(row, seed, menu_size):
    """Round-robin over families (or a task's menu_group, e.g. absence yes/no) in hash order."""
    by_family = {}
    for t in sorted(row['tasks'], key=lambda t: order(seed, 'menu-query', row['image_id'], t['task_id'])):
        by_family.setdefault(t.get('menu_group', t['family']), []).append(t['task_id'])
    for group, ids in by_family.items():
        # Groups with an alternate (absence yes/no) take one slot but alternate the answer across photos.
        alt = {t['task_id']: t.get('menu_alternate') for t in row['tasks'] if t.get('menu_group', t['family']) == group}
        if any(alt.values()):
            first = sorted({v for v in alt.values()}, key=lambda v: order(seed, 'menu-alternate', row['image_id'], v))
            lanes = [[i for i in ids if alt[i] == v] for v in first]
            by_family[group] = [i for pair in __import__('itertools').zip_longest(*lanes) for i in pair if i]
    families = sorted(by_family, key=lambda f: order(seed, 'menu-family', row['image_id'], f))
    menu = []
    while len(menu) < menu_size and any(by_family.values()):
        for f in families:
            if by_family[f] and len(menu) < menu_size:
                menu.append(by_family[f].pop(0))
    return menu


def build(source_bank, *, families, train_images, menu_size, probe_pool, anchors, seed, depth_facts, count_threshold, depth_ratio):
    vocab = tuple(source_bank['vocabulary']); contract = source_bank['compiler_contract']
    require(set(families) <= set(FAMILIES) and families, 'declared families')
    rows = {}
    for row in source_bank['images']:
        if row['split'] == 'eval':
            continue  # evaluation photographs never enter the learner
        r = {k: row[k] for k in ('image_id', 'split', 'image_path', 'image_sha256', 'image_rgb_sha256', 'image_size', 'facts')}
        r['tasks'] = compile_tasks(row, vocab, contract, families, depth_facts, count_threshold, depth_ratio)
        r['menu'] = menu_for(r, seed, menu_size) if r['split'] == 'train' else []
        rows[r['image_id']] = r
    train = sorted((r for r in rows.values() if r['split'] == 'train' and len(r['menu']) >= 2),
                   key=lambda r: order(seed, 'train-image', r['image_id']))
    if train_images != 'all':
        train = train[:int(train_images)]
    require(len(train) >= 8, 'at least two windows of training photographs')
    train = train[:len(train) - len(train) % 4]
    contexts = [[dict(image_id=r['image_id'], task_ids=list(r['menu'])) for r in train[4 * i:4 * i + 4]] for i in range(len(train) // 4)]
    # Fixed probes: the campaign's 64 addresses, which the conjunction family recompiles identically.
    original = source_bank['schedules'][0]['probes']
    require(all(a['task_id'] in {t['task_id'] for t in rows[a['image_id']]['tasks']} for a in original), 'original probes recompile')
    probe_rows = sorted((r for r in rows.values() if r['split'] == 'probe' and r['tasks']), key=lambda r: order(seed, 'probe-image', r['image_id']))
    pool, per_image = [], Counter()
    for r in probe_rows:
        for t in sorted(r['tasks'], key=lambda t: order(seed, 'probe-query', r['image_id'], t['task_id'])):
            if per_image[r['image_id']] < 4:
                pool.append(dict(image_id=r['image_id'], task_id=t['task_id'])); per_image[r['image_id']] += 1
    require(len(pool) >= 64, 'probe pool')
    pool = sorted(pool, key=lambda a: order(seed, 'probe-pool', a['image_id'], a['task_id']))[:max(probe_pool, 64)]
    taught = {c['image_id'] for w in contexts for c in w}
    spare = sorted((r for r in rows.values() if r['split'] == 'train' and r['image_id'] not in taught),
                   key=lambda r: order(seed, 'anchor-image', r['image_id']))[:anchors]
    for r in spare:
        r['split'] = 'anchor'; r['tasks'] = []; r['menu'] = []
    keep = taught | {a['image_id'] for a in original} | {a['image_id'] for a in pool} | {r['image_id'] for r in spare}
    images = [rows[k] for k in sorted(keep)]
    bank = dict(schema=BANK_SCHEMA, namespace=NAMESPACE, selection_seed=seed, vocabulary=list(vocab),
                source_bank_sha256=sha(SOURCE / 'bank.json'), source_data_root=json.loads((SOURCE / 'config.json').read_text())['source_data_root'],
                families={f: dict(contract, count_threshold=count_threshold) if f == 'count' else dict(contract, depth_ratio=depth_ratio) if f == 'depth' else dict(contract)
                          for f in families},
                settings=dict(batch_size=4, updates_per_window=2, probe_size=64, menu_size=menu_size, windows_per_epoch=len(contexts),
                              train_images=len(train), probe_pool=len(pool), anchors=len(spare)),
                images=images, schedules=dict(contexts=contexts, probe_fixed=deepcopy(original), probe_pool=pool),
                anchors=[dict(image_id=r['image_id'], prompt=ANCHOR_PROMPT) for r in spare])
    validate_bank(bank)
    receipt = dict(schema='natural-curriculum-bank-receipt-v1', families=list(families), train_images=len(train), windows_per_epoch=len(contexts),
                   menu_questions=sum(len(c['task_ids']) for w in contexts for c in w),
                   tasks_by_family=dict(Counter(t['family'] for r in images for t in r['tasks'] if r['split'] == 'train')),
                   menu_by_family=dict(Counter(rows[c['image_id']]['tasks'][[t['task_id'] for t in rows[c['image_id']]['tasks']].index(t)]['family']
                                               for w in contexts for c in w for t in c['task_ids'])),
                   multi_answer_menu_share=sum(len(next(t for t in rows[c['image_id']]['tasks'] if t['task_id'] == tid)['answers']) > 1
                                               for w in contexts for c in w for tid in c['task_ids']) / max(1, sum(len(c['task_ids']) for w in contexts for c in w)),
                   probe_pool=len(pool), probe_pool_by_family=dict(Counter(next(t for t in rows[a['image_id']]['tasks'] if t['task_id'] == a['task_id'])['family'] for a in pool)),
                   anchors=len(spare), evaluation_photos_included=0, references_loaded=False)
    return bank, receipt


# ----------------------------------------------------------------------------- mixed-component bank

METHOD_DATA = Path(os.environ.get('GLC_DATA_ROOT', ROOT / 'data'))
POOL_PREFIX = dict(textvqa_train='tvqa_', chartqa_train='chart_')
POOL_FAMILIES = dict(coco_train=('absence', 'count', 'depth'), textvqa_train=('ocr_rel',), chartqa_train=('chart',))


def benchmark_hashes(paths):
    """File and RGB hashes of every evaluation image we report on (benchmarks and in-domain photos)."""
    files, rgbs = set(), set()
    for path in paths:
        for row in json.loads(Path(path).read_text()):
            for im in row['images']:
                files.add(im['image_sha256']); rgbs.add(im['image_rgb_sha256'])
    return files, rgbs


def rgb_identity(path):
    from PIL import Image, ImageOps
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
        return list(image.size), hashlib.sha256(image.tobytes()).hexdigest()


def window_pools(weights, slots):
    """Deterministic interleaving: slot i goes to the pool furthest below its target share."""
    total = sum(weights.values()); used = Counter(); out = []
    for i in range(slots):
        pool = max(sorted(weights), key=lambda p: weights[p] / total * (i + 1) - used[p])
        out.append(pool); used[pool] += 1
    return out


def build_mixed(source_bank, component_tasks, heldout_tasks, *, train_counts, probe_photos, heldout_photos, weights,
                menu_size, probe_per_family, anchors, seed, eval_hashes):
    """One bank mixing every component family; see README of experiments/methods/ours/components."""
    vocab = tuple(source_bank['vocabulary']); contract = source_bank['compiler_contract']
    eval_files, eval_rgbs = eval_hashes
    by_image = {}
    for pool, tasks in component_tasks.items():
        for task in tasks:
            task = dict(task)
            if task['family'] == 'absence':
                task['menu_alternate'] = task['answers'][0]
            ident = POOL_PREFIX.get(pool, '') + task['image_id']; task['image_id'] = ident
            by_image.setdefault(ident, []).append(task)
    rows, reserve = {}, {}
    # COCO: training photos (teaching, component probes, anchors) and the campaign's probe photos.
    coco = [r for r in source_bank['images'] if r['split'] in ('train', 'probe')]
    for row in coco:
        r = {k: row[k] for k in ('image_id', 'split', 'image_path', 'image_sha256', 'image_rgb_sha256', 'image_size')}
        r['tasks'] = compile_tasks(row, vocab, contract, ('conjunction', 'multiplicity'), {}, .9, 1.25)
        if row['split'] == 'train':
            r['tasks'] += by_image.get(row['image_id'], [])
        require(len({t['task_id'] for t in r['tasks']}) == len(r['tasks']), 'unique task identities per photograph')
        r['pool'] = 'coco_train' if row['split'] == 'train' else 'coco_probe'
        rows[r['image_id']] = r
    coco_train = sorted((r for r in rows.values() if r['pool'] == 'coco_train'), key=lambda r: order(seed, 'coco-reserve', r['image_id']))
    reserve['coco_train'] = coco_train[:probe_photos['coco_train']]
    for r in reserve['coco_train']:
        r['split'] = 'probe'
    # TextVQA / ChartQA: image files only; hashed against every evaluation image before use.
    overlaps = Counter(); heldout = []; extra = Counter(); extra_ids = set()
    # More COCO unlabeled2017 photos (pool coco_extra; RT-DETRv2 facts from src.component_facts): teaching
    # photos in the coco_train pool, with the same spatial families as the bank photos; hashed like TextVQA.
    for pool in sorted(p for p in component_tasks if p.startswith('coco_') and p != 'coco_train'):
        manifest = json.loads((METHOD_DATA / f'{pool}.manifest.json').read_text())
        detected = {}
        for f in sorted((METHOD_DATA / 'facts/rtdetr' / pool).glob('part_*.jsonl')):
            for line in f.read_text().splitlines():
                d = json.loads(line); detected[d['image_id']] = d['facts']
        for f in sorted(manifest['files'], key=lambda f: order(seed, 'pool-order', pool, f['sha256'])):
            ident = Path(f['file']).stem
            if ident in rows or ident not in detected:
                continue
            path = METHOD_DATA / pool / f['file']
            size, rgb = rgb_identity(path)
            if f['sha256'] in eval_files or rgb in eval_rgbs:
                overlaps[pool] += 1; continue
            r = dict(image_id=ident, split='train', image_path=str(path), image_sha256=f['sha256'], image_rgb_sha256=rgb, image_size=size)
            r['tasks'] = compile_tasks(dict(r, facts=detected[ident]), vocab, contract, ('conjunction', 'multiplicity'), {}, .9, 1.25)
            r['tasks'] += by_image.get(ident, [])
            require(len({t['task_id'] for t in r['tasks']}) == len(r['tasks']), 'unique task identities per photograph')
            r['pool'] = 'coco_train'; rows[ident] = r; extra[pool] += 1; extra_ids.add(ident)
    for pool in ('textvqa_train', 'chartqa_train'):
        if pool not in component_tasks:
            continue
        manifest = json.loads((METHOD_DATA / f'{pool}.manifest.json').read_text())
        files = sorted(manifest['files'], key=lambda f: order(seed, 'pool-order', pool, f['sha256']))
        chosen = dict(probe=[], heldout=[], train=[])
        need = dict(probe=probe_photos[pool], heldout=heldout_photos[pool], train=train_counts[pool])
        for f in files:
            ident = POOL_PREFIX[pool] + Path(f['file']).stem
            tasks = by_image.get(ident, [])
            stage = next((s for s in ('probe', 'heldout', 'train') if len(chosen[s]) < need[s]), None)
            if stage is None:
                break
            if not tasks or (stage == 'train' and len(tasks) < 2):
                continue
            path = METHOD_DATA / pool / f['file']
            size, rgb = rgb_identity(path)
            if f['sha256'] in eval_files or rgb in eval_rgbs:
                overlaps[pool] += 1; continue
            r = dict(image_id=ident, split='train' if stage == 'train' else 'probe', image_path=str(path), image_sha256=f['sha256'],
                     image_rgb_sha256=rgb, image_size=size, tasks=tasks, pool=pool)
            if stage == 'heldout':
                heldout += [dict(t, image_path=str(path), image_sha256=f['sha256'], image_rgb_sha256=rgb, gold='component') for t in tasks]
            else:
                rows[ident] = r
            chosen[stage].append(r)
        reserve[pool] = chosen['probe']
        require(all(len(chosen[s]) == need[s] for s in need), f'enough {pool} images: ' + json.dumps({s: len(v) for s, v in chosen.items()}))
    for r in rows.values():
        r['menu'] = menu_for(r, seed, menu_size) if r['split'] == 'train' else []
    # Teaching images per pool, interleaved into four-image windows by the pool weights.
    teach = {}
    for pool in weights:
        # Photos covering more question families first (so no family is diluted), then hash order.
        candidates = sorted((r for r in rows.values() if r['pool'] == pool and r['split'] == 'train' and len(r['menu']) >= 2),
                            key=lambda r: (-len({x['family'] for x in r['tasks']}), order(seed, 'train-image', r['image_id'])))
        teach[pool] = candidates[:train_counts[pool]]
        require(len(teach[pool]) == train_counts[pool], f'enough {pool} teaching images ({len(candidates)})')
    total = sum(train_counts.values()) - sum(train_counts.values()) % 4
    slots, cursor, order_ = window_pools({p: train_counts[p] for p in weights if train_counts[p]}, total), Counter(), []
    for pool in slots:
        if cursor[pool] < len(teach[pool]):
            order_.append(teach[pool][cursor[pool]]); cursor[pool] += 1
    order_ = order_[:len(order_) - len(order_) % 4]
    contexts = [[dict(image_id=r['image_id'], task_ids=list(r['menu'])) for r in order_[4 * i:4 * i + 4]] for i in range(len(order_) // 4)]
    taught = {c['image_id'] for w in contexts for c in w}
    # Probes: balanced over families, one question per photo; fixed = the first questions of each family in turn.
    family_probes = {}
    sources = dict(conjunction=('coco_probe',), multiplicity=('coco_probe',), absence=('coco_train',), count=('coco_train',),
                   depth=('coco_train',), ocr_rel=('textvqa_train',), chart=('chartqa_train',))
    for family, pools in sources.items():
        photos = [r for r in rows.values() if r['split'] == 'probe' and r['pool'] in pools]
        photos.sort(key=lambda r: order(seed, 'probe-photo', family, r['image_id']))
        picked = []
        for r in photos:
            options = sorted((t for t in r['tasks'] if t['family'] == family), key=lambda t: order(seed, 'probe-query', r['image_id'], t['task_id']))
            if options:
                picked.append(dict(image_id=r['image_id'], task_id=options[0]['task_id']))
            if len(picked) == probe_per_family:
                break
        if picked:
            family_probes[family] = picked
    pool_probes = sorted((a for v in family_probes.values() for a in v), key=lambda a: order(seed, 'probe-pool', a['image_id'], a['task_id']))
    fixed, k = [], 0
    while len(fixed) < 64:
        for family in sorted(family_probes):
            if k < len(family_probes[family]) and len(fixed) < 64:
                fixed.append(family_probes[family][k])
        k += 1
    spare = sorted((r for r in rows.values() if r['pool'] == 'coco_train' and r['split'] == 'train' and r['image_id'] not in taught),
                   key=lambda r: order(seed, 'anchor-image', r['image_id']))[:anchors]
    for r in spare:
        r['split'] = 'anchor'; r['tasks'] = []; r['menu'] = []
    keep = taught | {a['image_id'] for a in pool_probes} | {a['image_id'] for a in fixed} | {r['image_id'] for r in spare}
    images = [rows[k] for k in sorted(keep)]
    for r in images:
        r.pop('pool', None)
    families = {f: dict(contract) for f in ('conjunction', 'multiplicity')}
    families.update(absence=dict(rule='RT-DETRv2 >= 0.85 present; absent needs no RT-DETRv2 box and OWLv2 max score below the threshold'),
                    count=dict(rule='RT-DETRv2 separated instances and OWLv2 box count agree'), depth=dict(rule='Depth Anything V2 nearness ratio'),
                    ocr_rel=dict(rule='Florence-2 OCR lines, strict direction, unique anchor'), chart=dict(rule='DePlot table: max, min, pairwise comparison'))
    bank = dict(schema=BANK_SCHEMA, namespace=NAMESPACE + '-mixed', selection_seed=seed, vocabulary=list(vocab),
                source_bank_sha256=sha(SOURCE / 'bank.json'), source_data_root=json.loads((SOURCE / 'config.json').read_text())['source_data_root'],
                families=families,
                settings=dict(batch_size=4, updates_per_window=2, probe_size=64, menu_size=menu_size, windows_per_epoch=len(contexts),
                              train_images=len(order_), probe_pool=len(pool_probes), anchors=len(spare), pool_weights=weights),
                images=images, schedules=dict(contexts=contexts, probe_fixed=fixed, probe_pool=pool_probes),
                anchors=[dict(image_id=r['image_id'], prompt=ANCHOR_PROMPT) for r in spare])
    validate_bank(bank)
    task_of = {(r['image_id'], t['task_id']): t for r in images for t in r['tasks']}
    receipt = dict(schema='natural-curriculum-mixed-bank-receipt-v1', windows_per_epoch=len(contexts), train_images=len(order_),
                   train_images_by_pool=dict(Counter(rows[c['image_id']]['image_id'].split('_')[0] if not c['image_id'].isdigit() else 'coco'
                                                     for w in contexts for c in w)),
                   menu_by_family=dict(Counter(task_of[c['image_id'], tid]['family'] for w in contexts for c in w for tid in c['task_ids'])),
                   absence_menu_answers=dict(Counter(task_of[c['image_id'], tid]['answers'][0] for w in contexts for c in w
                                                     for tid in c['task_ids'] if task_of[c['image_id'], tid]['family'] == 'absence')),
                   probe_pool_by_family={f: len(v) for f, v in family_probes.items()},
                   probe_fixed_by_family=dict(Counter(task_of[a['image_id'], a['task_id']]['family'] for a in fixed)),
                   heldout_by_family=dict(Counter(t['family'] for t in heldout + heldout_tasks)),
                   anchors=len(spare), evaluation_overlaps_dropped=dict(overlaps), evaluation_photos_included=0, references_loaded=False,
                   extra_coco_photos=dict(extra), extra_coco_photos_taught=len(taught & extra_ids))
    return bank, heldout + heldout_tasks, receipt


def main_mixed(argv):
    p = argparse.ArgumentParser(prog='curriculum_bank mixed')
    p.add_argument('out', type=Path)
    p.add_argument('--tasks', nargs='+', required=True, help='component_questions compile outputs (pool given inside each file)')
    p.add_argument('--heldout-tasks', nargs='*', default=[], help='compile outputs for coco_eval (gold: COCO for absence/count)')
    p.add_argument('--train', default='coco_train=2000,textvqa_train=1000,chartqa_train=1000')
    p.add_argument('--weights', default='coco_train=2,textvqa_train=1,chartqa_train=1')
    p.add_argument('--probe-photos', default='coco_train=256,textvqa_train=128,chartqa_train=128')
    p.add_argument('--heldout-photos', default='textvqa_train=500,chartqa_train=500')
    p.add_argument('--probe-per-family', type=int, default=64)
    p.add_argument('--menu-size', type=int, default=4); p.add_argument('--anchors', type=int, default=256)
    p.add_argument('--seed', type=int, default=2026100211)
    p.add_argument('--eval-requests', nargs='+', default=[str(ROOT / 'runs/quick_bench_20260924_001/data/requests.json'),
                                                         str(ROOT / 'runs/quick_bench_20260924_001/data/requests_8suite.json')])
    a = p.parse_args(argv)
    kv = lambda s, cast: {k: cast(v) for k, v in (x.split('=') for x in s.split(','))}
    component, held = {}, []
    for f in a.tasks:
        d = json.loads(Path(f).read_text()); component.setdefault(d['pool'], []).extend(d['tasks'])
    for f in a.heldout_tasks:
        d = json.loads(Path(f).read_text()); held += [dict(t, gold='coco' if t['family'] in ('absence', 'count') else 'component') for t in d['tasks']]
    source = json.loads((SOURCE / 'bank.json').read_text())
    files, rgbs = benchmark_hashes(a.eval_requests)
    files |= {r['image_sha256'] for r in source['images'] if r['split'] == 'eval'}; rgbs |= {r['image_rgb_sha256'] for r in source['images'] if r['split'] == 'eval'}
    bank, heldout, receipt = build_mixed(source, component, held, train_counts=kv(a.train, int), probe_photos=kv(a.probe_photos, int),
                                         heldout_photos=kv(a.heldout_photos, int), weights=kv(a.weights, float), menu_size=a.menu_size,
                                         probe_per_family=a.probe_per_family, anchors=a.anchors, seed=a.seed, eval_hashes=(files, rgbs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(bank, stream, sort_keys=True, separators=(',', ':'))
    a.out.with_name(a.out.stem + '.heldout.json').write_text(json.dumps(heldout))
    receipt.update(bank_sha256=sha(a.out), benchmark_images_hashed=len(files))
    a.out.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------- generative bank

def build_generative(probe_bank, heldout, source_bank, *, facts_dir, train_counts, seed, eval_hashes, anchor_prompt):
    """Teaching images for a generating Proposer: image + component facts only (the verifier's input), chosen by hash
    order (never by what the components found); probes and anchors from a mixed bank (`probe_bank`)."""
    from . import question_grammar as qg
    from .component_questions import load
    from .curriculum_train import ANCHOR_TOKENS
    eval_files, eval_rgbs = eval_hashes
    reserved = {r['image_id'] for r in probe_bank['images'] if r['split'] in ('probe', 'anchor')} | {t['image_id'] for t in heldout}
    coco_bank = {r['image_id']: r for r in source_bank['images'] if r['split'] == 'train'}
    root = Path(json.loads((SOURCE / 'config.json').read_text())['source_data_root'])
    rows, used, skipped = {}, Counter(), Counter()
    for pool in sorted(train_counts):
        comp = {c: load(facts_dir, c, pool) for c in dict(coco_train=('owl', 'depth'), coco_extra=('rtdetr', 'owl', 'depth'),
                                                            textvqa_train=('ocr',), chartqa_train=('chart',))[pool]}
        if pool == 'coco_train':
            files = [dict(file=None, image_id=i, sha256=r['image_sha256']) for i, r in coco_bank.items()]
        else:
            files = [dict(f, image_id=POOL_PREFIX.get(pool, '') + Path(f['file']).stem)
                     for f in json.loads((METHOD_DATA / f'{pool}.manifest.json').read_text())['files']]
        for f in sorted(files, key=lambda f: order(seed, 'generative-train', pool, f['sha256'])):
            if used[pool] == train_counts[pool]:
                break
            ident = f['image_id']; raw = ident.removeprefix(POOL_PREFIX.get(pool, ''))
            if ident in reserved or ident in rows:
                skipped['reserved'] += 1; continue
            if any(raw not in c for c in comp.values()):
                skipped[f'{pool}_missing_facts'] += 1; continue
            if pool == 'coco_train':
                b = coco_bank[ident]; facts = qg.photo_facts(b['facts'], comp['owl'][raw], comp['depth'][raw])
                r = {k: b[k] for k in ('image_id', 'image_path', 'image_sha256', 'image_rgb_sha256', 'image_size')}
                r['image_path'] = str(root / b['image_path'])
            else:
                path = METHOD_DATA / pool / f['file']; size, rgb = rgb_identity(path)
                if f['sha256'] in eval_files or rgb in eval_rgbs:
                    skipped[f'{pool}_evaluation_overlap'] += 1; continue
                facts = (qg.photo_facts(comp['rtdetr'][raw]['facts'], comp['owl'][raw], comp['depth'][raw]) if pool == 'coco_extra'
                         else qg.text_facts(comp['ocr'][raw]) if pool == 'textvqa_train' else qg.chart_facts(comp['chart'][raw]))
                r = dict(image_id=ident, image_path=str(path), image_sha256=f['sha256'], image_rgb_sha256=rgb, image_size=size)
            rows[ident] = dict(r, split='train', tasks=[], menu=[], facts=facts, pool=pool); used[pool] += 1
        require(used[pool] == train_counts[pool], f'enough {pool} teaching images: {used[pool]}')
    teach = {p: [r for r in rows.values() if r['pool'] == p] for p in train_counts}
    slots, cursor, order_ = window_pools(train_counts, sum(train_counts.values())), Counter(), []
    for pool in slots:
        order_.append(teach[pool][cursor[pool]]); cursor[pool] += 1
    order_ = order_[:len(order_) - len(order_) % 4]
    contexts = [[dict(image_id=r['image_id']) for r in order_[4 * i:4 * i + 4]] for i in range(len(order_) // 4)]
    require(anchor_prompt in ANCHOR_TOKENS, 'declared anchor prompt')
    # Probe and anchor rows keep their tasks; every path becomes absolute (source_data_root '/').
    images = [dict(r, menu=[], image_path=r['image_path'] if Path(r['image_path']).is_absolute() else str(root / r['image_path']))
              for r in probe_bank['images'] if r['split'] in ('probe', 'anchor')]
    images += [{k: v for k, v in r.items() if k != 'pool'} for r in rows.values()]
    bank = dict(schema=probe_bank['schema'], mode='generative', namespace=NAMESPACE + '-generative', selection_seed=seed,
                vocabulary=probe_bank['vocabulary'], source_bank_sha256=probe_bank['source_bank_sha256'], source_data_root='/',
                families=probe_bank['families'], settings=dict(probe_bank['settings'], windows_per_epoch=len(contexts), train_images=len(order_)),
                images=sorted(images, key=lambda r: r['image_id']),
                schedules=dict(contexts=contexts, probe_fixed=probe_bank['schedules']['probe_fixed'], probe_pool=probe_bank['schedules']['probe_pool']),
                anchors=[dict(a, prompt=anchor_prompt) for a in probe_bank['anchors']])
    from .curriculum_train import validate_bank
    validate_bank(bank)
    receipt = dict(schema='natural-curriculum-generative-bank-receipt-v1', windows_per_epoch=len(contexts), train_images=len(order_),
                   train_images_by_pool=dict(used), skipped=dict(skipped), facts_kinds=dict(Counter(r['facts']['kind'] for r in rows.values())),
                   probe_bank_sha256=None, anchor_prompt=anchor_prompt, evaluation_photos_included=0, references_loaded=False,
                   proposer_inputs='image + question_grammar.prompt(vocabulary) only; facts are read only by question_grammar.verify')
    return bank, receipt


def main_generative(argv):
    p = argparse.ArgumentParser(prog='curriculum_bank generative')
    p.add_argument('out', type=Path); p.add_argument('--probe-bank', type=Path, required=True, help='a mixed bank: probes and anchors')
    p.add_argument('--facts', type=Path, default=METHOD_DATA / 'facts')
    p.add_argument('--train', default='coco_train=3500,coco_extra=6500,chartqa_train=4000,textvqa_train=4000')
    p.add_argument('--anchor-prompt', choices=['describe', 'reason'], default='reason')
    p.add_argument('--seed', type=int, default=2026100311)
    p.add_argument('--eval-requests', nargs='+', default=[str(ROOT / 'runs/quick_bench_20260924_001/data/requests.json'),
                                                         str(ROOT / 'runs/quick_bench_20260924_001/data/requests_8suite.json')])
    a = p.parse_args(argv)
    from .curriculum_train import ANCHOR_PROMPT, REASON_PROMPT
    probe_bank = json.loads(a.probe_bank.read_text())
    held = a.probe_bank.with_name(a.probe_bank.stem + '.heldout.json')
    heldout = json.loads(held.read_text()) if held.exists() else []
    source = json.loads((SOURCE / 'bank.json').read_text())
    files, rgbs = benchmark_hashes(a.eval_requests)
    files |= {r['image_sha256'] for r in source['images'] if r['split'] == 'eval'}; rgbs |= {r['image_rgb_sha256'] for r in source['images'] if r['split'] == 'eval'}
    counts = {k: int(v) for k, v in (x.split('=') for x in a.train.split(','))}
    bank, receipt = build_generative(probe_bank, heldout, source, facts_dir=a.facts, train_counts=counts, seed=a.seed, eval_hashes=(files, rgbs),
                                     anchor_prompt=REASON_PROMPT if a.anchor_prompt == 'reason' else ANCHOR_PROMPT)
    with a.out.open('x') as stream:
        json.dump(bank, stream, sort_keys=True, separators=(',', ':'))
    receipt.update(bank_sha256=sha(a.out), probe_bank_sha256=sha(a.probe_bank), benchmark_images_hashed=len(files))
    a.out.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=1, sort_keys=True))


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'mixed':
        return main_mixed(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == 'generative':
        return main_generative(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--families', default='conjunction,multiplicity')
    p.add_argument('--train-images', default='all')
    p.add_argument('--menu-size', type=int, default=4)
    p.add_argument('--probe-pool', type=int, default=512)
    p.add_argument('--anchors', type=int, default=256)
    p.add_argument('--seed', type=int, default=2026092811)
    p.add_argument('--depth-facts', type=Path)
    p.add_argument('--count-threshold', type=float, default=.9)
    p.add_argument('--depth-ratio', type=float, default=1.25)
    a = p.parse_args()
    source = json.loads((SOURCE / 'bank.json').read_text())
    depth = json.loads(a.depth_facts.read_text()) if a.depth_facts else {}
    bank, receipt = build(source, families=tuple(a.families.split(',')), train_images=a.train_images, menu_size=a.menu_size,
                          probe_pool=a.probe_pool, anchors=a.anchors, seed=a.seed, depth_facts=depth,
                          count_threshold=a.count_threshold, depth_ratio=a.depth_ratio)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(bank, stream, sort_keys=True, separators=(',', ':'))
    receipt['bank_sha256'] = sha(a.out)
    a.out.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
