"""Build the fixed human-answer question bank for C8 (and the held-out probe for B6b) from VQAv2 TRAIN.

VQAv2 is not one of the eleven evaluation benchmarks. Its train questions use COCO train2014 photos, which are not in
POPE (val2014) or A-OKVQA val (val2017). As a further guard every bank photo is compared with every image of the
eleven benchmarks by a 64-bit difference hash; photos within Hamming distance 6 of any benchmark image are dropped.
One question per photo, the photo order and question choice from a fixed seed, natural question-type mix, and no
selection that looks at answers or model outputs.

    python3.12 make_vqav2_bank.py OUT_DIR   (needs network; run from the project root)
Writes OUT_DIR/{bank_train.json, bank_heldout.json, receipt.json}, images in OUT_DIR/images/.
"""
import hashlib, io, json, random, sys, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

SEED, N_TRAIN, N_HELD, OVERSAMPLE = 2026111001, 6000, 1000, 8000
ZIPS = {'q': 'https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip',
        'a': 'https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip'}
IMG = 'http://images.cocodataset.org/train2017/{:012d}.jpg'  # every train2014 photo is in train2017, same id
QB = Path('runs/quick_bench_20260924_001')
PANELS = {'data/requests.json': 'q25_s2500_4', 'data/requests_8suite.json': 'q35_main_s5000_8suite'}
ELEVEN = ('pope', 'hallusionbench', 'mmbench', 'mathvista', 'ai2d', 'aokvqa', 'chartqa', 'cvbench', 'mmmu', 'mmstar',
          'realworldqa')


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise


def dhash(img):
    g = img.convert('L').resize((9, 8), Image.LANCZOS)
    px = list(g.getdata())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


def main(out):
    out = Path(out); (out / 'images').mkdir(parents=True, exist_ok=True)
    raw = {}
    for k, url in ZIPS.items():
        z = out / Path(url).name
        if not z.exists():
            z.write_bytes(fetch(url))
        with zipfile.ZipFile(z) as f:
            raw[k] = json.loads(f.read(f.namelist()[0]))
        raw[k + '_sha256'] = hashlib.sha256(z.read_bytes()).hexdigest()
    ann = {a['question_id']: a for a in raw['a']['annotations']}
    by_img = {}
    for q in raw['q']['questions']:
        by_img.setdefault(q['image_id'], []).append(q)
    rng = random.Random(SEED)
    imgs = sorted(by_img); rng.shuffle(imgs); imgs = imgs[:OVERSAMPLE]
    picks = [rng.choice(sorted(by_img[i], key=lambda q: q['question_id'])) for i in imgs]

    def get(q):
        p = out / 'images' / f"{q['image_id']:012d}.jpg"
        if not p.exists():
            p.write_bytes(fetch(IMG.format(q['image_id'])))
        with Image.open(p) as im:
            return dhash(im)
    with ThreadPoolExecutor(16) as ex:
        bank_hash = list(ex.map(get, picks))

    bench = {}
    for req, panel in PANELS.items():
        roots = json.loads((QB / 'panels' / panel / 'config.json').read_text())['image_roots']
        for r in json.loads((QB / req).read_text()):
            if r['dataset'] in ELEVEN:
                for d in r['images']:
                    bench[str(Path(roots[r['dataset']]) / d['image_relpath'])] = r['dataset']

    def bh(p):
        with Image.open(p) as im:
            return dhash(im)
    with ThreadPoolExecutor(16) as ex:
        bench_hash = list(ex.map(bh, list(bench)))
    near = [min(bin(h ^ b).count('1') for b in bench_hash) for h in bank_hash]

    rows = []
    for q, d in zip(picks, near):
        if d <= 6:
            continue
        a = ann[q['question_id']]
        rows.append(dict(qid=q['question_id'], image_id=q['image_id'],
                         image_path=str((out / 'images' / f"{q['image_id']:012d}.jpg").resolve()),
                         question=q['question'], answers=[x['answer'] for x in a['answers']],
                         answer_type=a['answer_type'], question_type=a['question_type'], min_bench_hamming=d))
    assert len(rows) >= N_TRAIN + N_HELD, len(rows)
    train, held = rows[:N_TRAIN], rows[N_TRAIN:N_TRAIN + N_HELD]
    for name, part in (('bank_train.json', train), ('bank_heldout.json', held)):
        (out / name).write_text(json.dumps(part, indent=0))
    types = lambda part: {t: sum(r['answer_type'] == t for r in part) for t in ('yes/no', 'number', 'other')}
    receipt = dict(seed=SEED, zip_sha256={k: raw[k + '_sha256'] for k in ZIPS}, oversampled=len(picks),
                   dropped_near_benchmark=sum(d <= 6 for d in near), benchmark_images=len(bench),
                   train=len(train), heldout=len(held), train_types=types(train), heldout_types=types(held),
                   bank_train_sha256=hashlib.sha256((out / 'bank_train.json').read_bytes()).hexdigest(),
                   bank_heldout_sha256=hashlib.sha256((out / 'bank_heldout.json').read_bytes()).hexdigest())
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main(sys.argv[1])
