#!/usr/bin/env python3
"""Training-image vs benchmark-image overlap audit for every method's training images (17 Nov 2026; user: "make sure
our evaluation pipeline is robust", item 2). Images and hashes only: no benchmark question or answer field is read.

Training sets: 'baselines' = method_data/coco_unlabeled2017_train (the 4,096 photos VISE, CVPD and EvoLMM trained on);
'ours_v7' = every image of runs/generative_v7_20261015/bank.json (train, probe, anchor). Benchmark images: every image
of the 27,816 evaluation requests (11 suites), loaded from the evaluator's own image roots.
Checks: (1) exact file sha256, (2) exact decoded-RGB sha256, (3) COCO 12-digit image id in both file names, (4) near
duplicates: 64-bit difference hash at Hamming distance <= 10, confirmed by the Pearson correlation of 32x32 grayscale
thumbnails (>= 0.95 = duplicate, reported with both paths for a visual check). Released checkpoints trained elsewhere
(MM-Zero) and the backbones' own pretraining data cannot be checked here.

  python3 overlap_check.py OUT.json [workers]     (on LUMI, CPU)
"""
import hashlib, json, os, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

P = Path(os.environ.get('GLC_PROJECT_ROOT', Path(__file__).resolve().parents[3]))
DATA_ROOT = Path(os.environ.get('GLC_DATA_ROOT', P / 'data'))
QB = P / 'runs/quick_bench_20260924_001'
PANELS = {'data/requests.json': 'q25_s2500_4', 'data/requests_8suite.json': 'q35_main_s5000_8suite'}
ELEVEN = {'pope', 'hallusionbench', 'mmbench', 'mathvista', 'ai2d', 'aokvqa', 'chartqa', 'cvbench', 'mmmu', 'mmstar',
          'realworldqa'}
COCO = re.compile(r'(?<!\d)(\d{12})(?!\d)')


def describe(path):
    raw = Path(path).read_bytes()
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        gray = rgb.convert('L')
        d = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        thumb = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        bits = (d[:, 1:] > d[:, :-1]).ravel()
        return dict(path=str(path), sha=hashlib.sha256(raw).hexdigest(), rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    dhash=int(''.join('1' if b else '0' for b in bits), 2), thumb=thumb.tolist(), size=rgb.size,
                    coco=(COCO.findall(Path(path).name) or [None])[-1])


def main():
    out, workers = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 16
    train = {'baselines': sorted(map(str, (DATA_ROOT / 'coco_unlabeled2017_train').glob('*'))),
             'ours_v7': sorted({r['image_path'] for r in json.loads((P / 'runs/generative_v7_20261015/bank.json').read_text())['images']})}
    bench, uses = {}, {}  # one entry per benchmark image file; uses = request ids per file
    for req, panel in PANELS.items():
        roots = json.loads((QB / 'panels' / panel / 'config.json').read_text())['image_roots']
        for r in json.loads((QB / req).read_text()):
            if r['dataset'] in ELEVEN:
                for im in r['images']:
                    f = str(Path(roots[r['dataset']]) / im['image_relpath'])
                    bench.setdefault(f, dict(dataset=r['dataset'], stored_sha=im['image_sha256'], stored_rgb=im['image_rgb_sha256']))
                    uses.setdefault(f, []).append(r['request_id'])
    print(json.dumps(dict(train={k: len(v) for k, v in train.items()}, benchmark_files=len(bench))), flush=True)
    with Pool(workers) as pool:
        T = {k: pool.map(describe, v, chunksize=64) for k, v in train.items()}
        B = pool.map(describe, list(bench), chunksize=64)
    bad_store = [b['path'] for b in B if b['sha'] != bench[b['path']]['stored_sha'] or b['rgb'] != bench[b['path']]['stored_rgb']]
    bh = np.array([b['dhash'] for b in B], dtype=np.uint64); bt = np.array([b['thumb'] for b in B], dtype=np.float32)
    bt = (bt - bt.mean(1, keepdims=True)) / (bt.std(1, keepdims=True) + 1e-6)
    report = dict(benchmark_files=len(B), benchmark_requests=sum(map(len, uses.values())),
                  benchmark_files_not_matching_stored_hashes=bad_store, sets={})
    for name, rows in T.items():
        sha = {b['sha'] for b in B}; rgb = {b['rgb'] for b in B}; coco = {b['coco'] for b in B if b['coco']}
        exact_file = [t['path'] for t in rows if t['sha'] in sha]; exact_rgb = [t['path'] for t in rows if t['rgb'] in rgb]
        coco_ids = [t['path'] for t in rows if t['coco'] and t['coco'] in coco]
        near, checked = [], 0
        for t in rows:
            x = np.uint64(t['dhash']) ^ bh
            dist = np.array([bin(int(v)).count('1') for v in x]) if len(x) < 64 else \
                np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            for j in np.nonzero(dist <= 10)[0]:
                checked += 1
                a = np.asarray(t['thumb'], dtype=np.float32); a = (a - a.mean()) / (a.std() + 1e-6)
                corr = float((a * bt[j]).mean())
                if corr >= 0.95:
                    near.append(dict(train=t['path'], benchmark=B[j]['path'], dataset=bench[B[j]['path']]['dataset'],
                                     hamming=int(dist[j]), corr=round(corr, 4), requests=len(uses[B[j]['path']])))
        report['sets'][name] = dict(images=len(rows), exact_file=exact_file, exact_rgb=exact_rgb, coco_id=coco_ids,
                                    dhash_candidates_checked=checked, near_duplicates=near,
                                    near_duplicate_requests=sum(n['requests'] for n in near))
        print(name, json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report['sets'][name].items()}), flush=True)
    out.write_text(json.dumps(report, indent=1))
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
