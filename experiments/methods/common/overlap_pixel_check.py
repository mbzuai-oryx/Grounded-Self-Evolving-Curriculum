import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
from multiprocessing import Pool
_ROOT = Path(os.environ.get('GLC_PROJECT_ROOT', Path(__file__).resolve().parents[3]))
R = str(_ROOT / 'runs/overlap_audit_20261117/overlap_audit.json')
n=json.load(open(R))['sets']['ours_v7']['near_duplicates']
def f(x):
    A=Image.open(x['train']).convert('RGB'); B=Image.open(x['benchmark']).convert('RGB')
    same=A.size==B.size
    if not same: A=A.resize(B.size, Image.BILINEAR)
    d=np.abs(np.asarray(A,dtype=np.int16)-np.asarray(B,dtype=np.int16)).max(2)
    return dict(x, same_size=same, train_size=Image.open(x['train']).size, bench_size=B.size, frac_diff40=float((d>40).mean()), mad=float(d.mean()))
with Pool(32) as p: out=p.map(f, n, chunksize=16)
out.sort(key=lambda r:r['frac_diff40'])
json.dump(out, open(_ROOT / 'runs/overlap_audit_20261117/near_duplicates_pixel_check.json','w'), indent=1)
fr=np.array([r['frac_diff40'] for r in out])
print('pairs',len(out),'same size',sum(r['same_size'] for r in out))
for t in [0.0005,0.001,0.002,0.005,0.01,0.02]: print('frac<',t, int((fr<t).sum()))
for r in out[:6]: print(round(r['frac_diff40'],5), round(r['mad'],2), r['same_size'], r['train_size'], r['bench_size'], r['train'].split('/')[-1], r['benchmark'].split('/')[-1][:20], r['dataset'])
