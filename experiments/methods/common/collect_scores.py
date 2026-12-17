#!/usr/bin/env python3
"""Pull eval_peft.py answers from LUMI, score them here, and merge the eleven headline metrics.

  python3 experiments/methods/common/collect_scores.py REMOTE_DIR PANEL_DIR [--results results/shared_evaluator_scores.json]

REMOTE_DIR (on LUMI) holds <endpoint>/shard_*.jsonl. Answers are copied to PANEL_DIR/outputs/<endpoint>; references
stay on this machine. Only endpoints with all 27,816 answers are scored (others go to PANEL_DIR/incomplete).
Metrics: POPE accuracy, HallusionBench aAcc, MMBench circular, MathVista (score_quick_bench.py); RealWorldQA,
CV-Bench (mean of 2D and 3D), MMStar, ChartQA relaxed, AI2D (score_panel_c.py); MMMU, A-OKVQA (score_three.py,
through score_three_oldssd.py while the answer keys are only on the read-only /mnt/oldssd mount).
"""
import argparse, io, json, shutil, subprocess, sys, tarfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
QB = PROJECT / 'runs/quick_bench_20260924_001'
REQUESTS = 27816
ELEVEN = ('mmmu', 'aokvqa', 'realworldqa', 'cvbench', 'mmstar', 'chartqa', 'ai2d', 'pope_acc', 'hallusionbench_aacc',
          'mmbench_circular', 'mathvista')


def pull(remote, panel):
    got = subprocess.run([sys.executable, str(PROJECT / 'src/lumi.py'), f'cd {remote} && tar czf - */shard_*.jsonl'], capture_output=True)
    if got.returncode or not got.stdout:
        raise SystemExit('no answers to pull yet: ' + got.stderr.decode(errors='replace')[-300:])
    data = got.stdout
    staging = panel / 'pulled'; shutil.rmtree(staging, ignore_errors=True); staging.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        tar.extractall(staging, filter='data')
    complete = {}
    for ep in sorted(p for p in staging.iterdir() if p.is_dir()):
        ids = {json.loads(line)['request_id'] for f in ep.glob('shard_*.jsonl') for line in f.read_text().splitlines() if line.strip()}
        target = panel / ('outputs' if len(ids) == REQUESTS else 'incomplete') / ep.name
        shutil.rmtree(panel / 'outputs' / ep.name, ignore_errors=True); shutil.rmtree(panel / 'incomplete' / ep.name, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(ep), target)
        complete[ep.name] = len(ids)
    shutil.rmtree(staging)
    return complete


def score(panel):
    three = 'score_three.py' if (Path('/ssd1') / 'ICLR_project').exists() else None
    runs = [[sys.executable, str(QB / 'score_quick_bench.py'), str(panel)], [sys.executable, str(QB / 'score_panel_c.py'), str(panel)],
            [sys.executable, str(QB / three)] if three else [sys.executable, str(Path(__file__).with_name('score_three_oldssd.py'))]]
    runs[2].append(str(panel))
    for cmd in runs:
        done = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f'{Path(cmd[1]).name} failed:\n{done.stderr[-2000:]}')
    quick = json.loads((panel / 'scores.json').read_text()); c = json.loads((panel / 'panel_c_scores.json').read_text())
    three = json.loads((panel / 'three_scores.json').read_text()); out = {}
    for ep in sorted(quick):
        s = quick[ep]['scores']
        row = dict(mmmu=three['mmmu'][ep], aokvqa=three['aokvqa'][ep], realworldqa=c[ep]['realworldqa']['score'],
                   cvbench=c[ep]['cvbench']['score'], mmstar=c[ep]['mmstar']['score'], chartqa=c[ep]['chartqa']['score'],
                   ai2d=c[ep]['ai2d']['score'], pope_acc=s['pope']['accuracy'], hallusionbench_aacc=s['hallusionbench']['aAcc'],
                   mmbench_circular=s['mmbench']['circular'], mathvista=s['mathvista']['accuracy'])
        row = {k: round(v, 2) for k, v in row.items()}
        row['average_11'] = round(sum(row[k] for k in ELEVEN) / len(ELEVEN), 2)
        out[ep] = row
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('remote'); p.add_argument('panel', type=Path)
    p.add_argument('--results', type=Path, default=PROJECT / 'results/shared_evaluator_scores.json'); a = p.parse_args()
    counts = pull(a.remote, a.panel)
    print('answers per endpoint:', counts)
    if not (a.panel / 'outputs').is_dir() or not any((a.panel / 'outputs').iterdir()):
        return print('no complete endpoint yet')
    rows = score(a.panel)
    results = json.loads(a.results.read_text())
    results['scores'].update({ep: dict(r, source=a.remote) for ep, r in rows.items()})
    a.results.write_text(json.dumps(results, indent=1) + '\n')
    base = next((rows[k] for k in rows if k.startswith('base')), None)
    print(f"{'endpoint':22s}" + ''.join(f'{k[:8]:>9s}' for k in ELEVEN) + f"{'avg11':>8s}{'vs base':>9s}")
    for ep, r in rows.items():
        delta = f"{r['average_11'] - base['average_11']:+9.2f}" if base else ''
        print(f'{ep:22s}' + ''.join(f'{r[k]:9.2f}' for k in ELEVEN) + f"{r['average_11']:8.2f}{delta}")


if __name__ == '__main__':
    main()
