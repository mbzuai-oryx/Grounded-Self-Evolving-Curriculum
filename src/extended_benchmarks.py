"""Public preparation and deterministic metrics for the eight-suite evaluation.

No model, training, private reference loader, or scheduler is imported. Source
Parquet packages contain labels and stay local; preparation projects only the
listed public columns. Scoring accepts already released references explicitly.
"""
import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import re

from PIL import Image, ImageOps

SCHEMA = 'multibackbone-extended-benchmarks-v1'
COUNTS = dict(mmmu=900, aokvqa=1145, textvqa=5000, realworldqa=765,
              cvbench=2638, mmstar=1500, chartqa=2500, ai2d=3088)
CAPS = {name: 2048 if name in ('mmmu', 'mmstar') else 64 for name in COUNTS}
NEW = tuple(list(COUNTS)[3:])
PUBLIC_COLUMNS = {
    'realworldqa': ['image', 'question'],
    'cvbench': ['idx', 'type', 'task', 'image', 'question', 'choices', 'prompt',
                'filename', 'source', 'source_dataset', 'source_filename'],
    'mmstar': ['index', 'question', 'image', 'category', 'l2_category', 'meta_info'],
    'chartqa': ['image', 'query', 'human_or_machine'],
    'ai2d': ['question', 'options', 'image'],
}
ROW_KEYS = {'index', 'request_id', 'question', 'images', 'dataset', 'global_index'}
IMAGE_KEYS = {'slot', 'image_id', 'image_relpath', 'image_sha256',
              'image_rgb_sha256', 'width', 'height'}
MC_INSTRUCTION = "\nAnswer with the option's letter from the given choices directly."


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def validate_requests(rows):
    need(len(rows) == sum(COUNTS.values()) and Counter(r['dataset'] for r in rows) == COUNTS,
         'all eight complete benchmark populations')
    need(len({r['request_id'] for r in rows}) == len(rows), 'unique request identities')
    per_dataset = Counter()
    for i, row in enumerate(rows):
        name = row['dataset']
        need(set(row) == ROW_KEYS and row['global_index'] == i and
             row['index'] == per_dataset[name], 'ordered label-free request schema')
        need(isinstance(row['question'], str) and row['question'].strip(), 'public prompt')
        slots = []
        for image in row['images']:
            rel = Path(image['image_relpath'])
            need(set(image) == IMAGE_KEYS and not rel.is_absolute() and '..' not in rel.parts,
                 'safe public image descriptor')
            need(all(type(image[k]) is int and image[k] > 0 for k in ('slot', 'width', 'height')),
                 'positive image dimensions and slot')
            need(all(re.fullmatch('[0-9a-f]{64}', image[k]) for k in
                     ('image_sha256', 'image_rgb_sha256')), 'literal image hashes')
            slots.append(image['slot'])
        mentions = [int(v) for v in re.findall(r'<image ([1-9][0-9]*)>', row['question'])]
        need(slots and len(slots) == len(set(slots)) and set(mentions) == set(slots),
             'exact image placeholders')
        per_dataset[name] += 1


def _image(root, suite, value):
    raw = value['bytes'] if isinstance(value, dict) else value
    need(isinstance(raw, bytes) and raw, 'embedded public image bytes')
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        image.load()
    rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
    encoded = io.BytesIO(); image.save(encoded, format='PNG', compress_level=1); data = encoded.getvalue()
    file_sha = hashlib.sha256(data).hexdigest()
    rel = 'images/' + file_sha + '.png'
    dest = root / 'public' / suite / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        need(sha(dest) == file_sha, 'existing identical image')
    else:
        with dest.open('xb') as f: f.write(data)
    return dict(slot=1, image_id=suite + ':' + rgb_sha, image_relpath=rel,
                image_sha256=file_sha, image_rgb_sha256=rgb_sha,
                width=image.width, height=image.height)


def _public_prompt(suite, row):
    if suite == 'ai2d':
        options = row['options']
        need(2 <= len(options) <= 26 and all(isinstance(x, str) for x in options), 'AI2D options')
        return row['question'].strip() + '\n' + '\n'.join(
            chr(65+i) + '. ' + text for i, text in enumerate(options)) + MC_INSTRUCTION
    if suite == 'cvbench':
        return row['prompt'].strip() + MC_INSTRUCTION
    if suite == 'chartqa':
        return row['query'].strip() + '\nAnswer the question using a single word or phrase.'
    if suite == 'mmstar':
        # The packaged image is attached once. Some source questions already
        # refer to numbered source images within that packaged figure. Preserve
        # those numbers as text, rather than creating additional image slots.
        question = re.sub(r'<image ([1-9][0-9]*)>', r'image \1', row['question'])
        return question.strip() + MC_INSTRUCTION
    return row['question'].strip()  # Preserve RealWorldQA's native instructions.


def overlap_audit(rows, metadata, bank):
    """Hash/source-identity overlap only; never inspect benchmark answer fields."""
    taught = {v['image_id'] for s in bank['schedules'] for v in s['contexts']}
    probed = {v['image_id'] for s in bank['schedules'] for v in s['probes']}
    sets = dict(actual_teaching=taught, actual_feedback=probed,
                available_train_probe={r['image_id'] for r in bank['images'] if r['split'] in ('train', 'probe')})
    by_id = {r['image_id']: r for r in bank['images']}
    hashes = {name: {by_id[i]['image_rgb_sha256'] for i in ids} for name, ids in sets.items()}
    original = {name: {by_id[i]['source_image_sha256'] for i in ids} for name, ids in sets.items()}
    matches = {name: [] for name in sets}
    occurrences = defaultdict(list)
    for row in rows:
        meta = metadata.get(row['request_id'], {})
        source = meta.get('source', {})
        if isinstance(source, str): source = json.loads(source)
        need(isinstance(source, dict), 'public source metadata is an object')
        filename = source.get('source_filename', '')
        # Only explicitly COCO-provenanced filenames can identify a COCO photo.
        coco = None
        if 'coco' in (str(source.get('source', ''))+' '+str(source.get('source_dataset', ''))).lower():
            m = re.search(r'(\d{12})(?:\.[A-Za-z]+)?$', filename)
            if m: coco = m.group(1)
        for im in row['images']:
            occurrences[(im['width'], im['height'], im['image_rgb_sha256'])].append(row['request_id'])
        for name, ids in sets.items():
            if (coco in ids or any(im['image_rgb_sha256'] in hashes[name] or
                                  im['image_sha256'] in original[name] for im in row['images'])):
                matches[name].append(row['request_id'])
    duplicates = [v for v in occurrences.values() if len({x.split(':')[0] for x in v}) > 1]
    return dict(schema=SCHEMA+'-overlap-audit', references_loaded=False, population_unchanged=True,
                training_populations={k: len(v) for k, v in sets.items()},
                matches={k: dict(count=len(v), request_ids=v) for k, v in matches.items()},
                cross_suite_identical_rgb_groups=duplicates,
                limitation='Exact RGB/file hashes and explicit COCO IDs only; resized/edited matches and unknown backbone pretraining overlap are not excluded.')


def prepare_public(root, existing_requests, existing_image_roots, training_bank):
    """Read projected public columns only. Reference-bearing packages stay local."""
    import pyarrow.parquet as pq
    root = Path(root).absolute(); manifest = read(root/'dataset_sources.json')
    rows = read(existing_requests)
    need(len(rows) == 7045 and Counter(r['dataset'] for r in rows) ==
         {k: COUNTS[k] for k in ('mmmu', 'aokvqa', 'textvqa')}, 'literal original three populations')
    need(set(manifest) == set(NEW), 'exact five new pinned datasets')
    metadata = {}; packages = []; roots = dict(existing_image_roots)
    for suite in NEW:
        roots[suite] = str(root/'public'/suite); index = 0
        for descriptor in manifest[suite]['files']:
            package = root/descriptor['path']
            need(sha(package) == descriptor['sha256'] and package.stat().st_size == descriptor['bytes'], 'pinned dataset bytes')
            parquet = pq.ParquetFile(package)
            columns = PUBLIC_COLUMNS[suite]
            need(set(columns) <= set(parquet.schema_arrow.names) and
                 not {'answer', 'label', 'solution', 'rationale', 'lecture'} & set(columns), 'explicit public column projection')
            packages.append(dict(dataset=suite, path=descriptor['path'], sha256=descriptor['sha256'],
                                 rows=parquet.metadata.num_rows, columns_read=columns))
            local_row = 0
            for batch in parquet.iter_batches(batch_size=32, columns=columns):
                for public in batch.to_pylist():
                    request_id = suite+':'+str(index)
                    image = _image(root, suite, public['image'])
                    rows.append(dict(index=index, global_index=len(rows), dataset=suite,
                                     request_id=request_id, question='<image 1> '+_public_prompt(suite, public), images=[image]))
                    meta = dict(dataset=suite, package=descriptor['path'], package_row=local_row)
                    if suite in ('ai2d', 'cvbench'):
                        meta['choices'] = public['options' if suite == 'ai2d' else 'choices']
                    if suite == 'cvbench':
                        meta.update(group=public['type'], task=public['task'], source={k: public[k] for k in
                                    ('source', 'source_dataset', 'source_filename', 'filename')})
                    if suite == 'mmstar':
                        source = public['meta_info']
                        if isinstance(source, str): source = json.loads(source)
                        need(isinstance(source, dict), 'MMStar public source metadata')
                        meta.update(category=public['category'], l2_category=public['l2_category'], source=source)
                    if suite == 'chartqa': meta['group'] = 'human' if public['human_or_machine'] == 0 else 'machine'
                    metadata[request_id] = meta; index += 1; local_row += 1
        need(index == COUNTS[suite], 'exact full split '+suite)
    validate_requests(rows)
    overlap = overlap_audit(rows, metadata, read(training_bank))
    save(root/'requests.json', rows); save(root/'metric_metadata.json', metadata)
    save(root/'image_roots.json', roots); save(root/'overlap_audit.json', overlap)
    receipt = dict(schema=SCHEMA+'-public-preparation', status='PASS', references_loaded=False,
                   label_columns_read=[], model_calls=0, requests=len(rows), counts=COUNTS,
                   token_caps=CAPS, source_packages=packages,
                   original_requests_sha256=sha(existing_requests), training_bank_sha256=sha(training_bank),
                   output_sha256={n: sha(root/n) for n in ('requests.json','metric_metadata.json','image_roots.json','overlap_audit.json')},
                   source_packages_for_native_staging=False)
    save(root/'public_preparation.json', receipt)
    return receipt


def strict_choice(text, choices):
    """Complete short answer only; no random or text-internal letter fallback."""
    if not isinstance(text, str): return ''
    match = re.fullmatch(r'\s*\(?([A-Z])\)?[\.]?\s*', text)
    return match.group(1) if match and match.group(1) in choices else ''


def load_deterministic_extractor(root):
    """Load the exact small, public lmms-eval extractor; no model or labels."""
    import importlib.util
    root = Path(root)
    descriptor = read(root/'scoring_sources.json')['mcq_extract.py']
    path = root/descriptor['path']
    need(descriptor['revision'] == '14b9c079873445a039a3eb822d5b30fa595d0f9b'
         and sha(path) == descriptor['sha256'], 'pinned deterministic MC extractor')
    spec = importlib.util.spec_from_file_location('_extended_pinned_mcq', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.extract_mcq_answer


def relaxed_chart(prediction, target):
    """ChartQA 5% numeric tolerance; zero/non-numeric target uses text equality.

    Matches the pinned lmms-eval/Qwen-VL implementation, including percent
    conversion and the zero-target exact-string rule. Whitespace strip is the
    explicit short-answer preprocessing applied consistently to predictions.
    """
    def number(text):
        try: return float(text[:-1])/100 if text.endswith('%') else float(text)
        except (ValueError, TypeError): return None
    p, t = number(prediction), number(target)
    if p is not None and t:
        return math.isfinite(p) and math.isfinite(t) and abs(p-t)/abs(t) <= .05
    return prediction.lower() == target.lower()


def score_rows(dataset, predictions, references, metadata, *, mcq_extractor=None):
    """Pure scorer, called only after caller's complete prediction admission.

    predictions/references are request_id -> text / released answer(s). The
    optional, explicitly pinned deterministic extractor yields a sensitivity
    column. Strict short-answer parsing remains the primary MC column.
    Existing MMMU/AOK/Text use their unchanged official scorer separately.
    """
    need(dataset in NEW and len(predictions) == COUNTS[dataset] and
         set(predictions) == set(references) == {rid for rid, m in metadata.items() if m['dataset'] == dataset},
         'complete new benchmark scores')
    scored = []
    for rid, text in predictions.items():
        need(metadata[rid]['dataset'] == dataset and isinstance(text, str), 'literal dataset/text')
        meta = metadata[rid]; gold = references[rid]; parsed = ''; flexible = None
        text = text.strip()
        if dataset == 'chartqa':
            need(isinstance(gold, list) and gold and all(isinstance(g, str) for g in gold), 'ChartQA released answer list')
            value = float(any(relaxed_chart(text, g) for g in gold)); valid = bool(text)
        else:
            need(isinstance(gold, str), 'released text target')
            choices = [chr(65+i) for i in range(len(meta.get('choices', ['A','B','C','D'])))]
            if dataset == 'ai2d':
                need(gold.isdigit() and int(gold) < len(choices), 'native AI2D zero-based label')
                gold = choices[int(gold)]
            elif dataset == 'cvbench': gold = gold.strip().strip('()')
            if dataset != 'realworldqa' or gold.strip().upper() in choices:
                gold = gold.strip().upper(); need(gold in choices, 'native MC label')
                parsed = strict_choice(text, choices); value = float(parsed == gold); valid = bool(parsed)
                if mcq_extractor is not None:
                    flexible = float(mcq_extractor(text, choices=choices) == gold)
            else:
                parsed = text.lower().rstrip('.'); value = float(parsed == gold.strip().lower()); valid = bool(text)
                if mcq_extractor is not None: flexible = value
        scored.append(dict(request_id=rid, score=value, parsed=parsed, invalid=not valid,
                           flexible_score=flexible, group=meta.get('group'), category=meta.get('category'),
                           l2_category=meta.get('l2_category')))
    mean = lambda values: math.fsum(values)/len(values)
    groups = {}
    for key in ('group','category','l2_category'):
        names = sorted({r[key] for r in scored if r[key] is not None})
        if names: groups[key] = {n: dict(n=sum(r[key]==n for r in scored),
            accuracy=mean([r['score'] for r in scored if r[key]==n])) for n in names}
    overall = mean([r['score'] for r in scored])
    if dataset == 'cvbench':
        need(set(groups['group']) == {'2D','3D'}, 'both official CV-Bench components')
        overall = mean([groups['group'][k]['accuracy'] for k in ('2D','3D')])
    return dict(dataset=dataset, questions=len(scored), metric='balanced_2d_3d_accuracy' if dataset=='cvbench'
                else 'relaxed_accuracy' if dataset=='chartqa' else 'strict_accuracy', estimate=overall,
                micro_accuracy=mean([r['score'] for r in scored]), invalid=sum(r['invalid'] for r in scored),
                groups=groups, flexible_micro_accuracy=None if mcq_extractor is None or dataset=='chartqa'
                else mean([r['flexible_score'] for r in scored]), rows=scored,
                external_judge=False, all_attempts_in_denominator=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--root')
    parser.add_argument('--existing-requests');parser.add_argument('--existing-image-roots')
    parser.add_argument('--training-bank');args=parser.parse_args()
    need(args.prepare and all((args.root,args.existing_requests,args.existing_image_roots,args.training_bank)), 'explicit public-only preparation')
    print(json.dumps(prepare_public(args.root,args.existing_requests,read(args.existing_image_roots),args.training_bank),sort_keys=True))


if __name__=='__main__': main()
