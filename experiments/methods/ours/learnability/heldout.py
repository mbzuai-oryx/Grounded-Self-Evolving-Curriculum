"""Paired, fixed-panel learnability for new final-answer bank runs."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from src.curriculum_bank import rgb_identity
from src.verified_train import sha


class HeldoutProbe:
    def __init__(self, spec_path, training_items, run_dir, endpoint, cap, score):
        spec_path = Path(spec_path).resolve()
        spec = json.loads(spec_path.read_text())
        bank_path = spec_path.parent / spec['bank']
        self.items = json.loads(bank_path.read_text())
        self.kind = spec['kind']
        self.min_gain = spec['min_gain']
        self.max_cut_increase = spec['max_cut_increase']
        self.per_family_min_headroom = float(spec.get('per_family_min_headroom', 0.0))
        if not (0 < self.min_gain <= 1 and 0 <= self.max_cut_increase <= 1 and endpoint > 0):
            raise ValueError('Invalid learnability margin, cutoff margin or endpoint')

        probe_qids = {row['qid'] for row in self.items}
        if None in probe_qids or len(probe_qids) != len(self.items) or not any(row['kind'] == self.kind for row in self.items):
            raise ValueError('Probe needs unique question IDs and a nonempty target family')
        probe_paths = {Path(row['image_path']).resolve() for row in self.items}
        training_paths = {Path(row['image_path']).resolve() for row in training_items}
        if probe_paths & training_paths:
            raise ValueError('Learnability probe overlaps the training bank')
        pixels = {str(path): rgb_identity(path) for path in sorted(probe_paths)}
        seen = {(tuple(size), digest) for size, digest in pixels.values()}
        sorted_train = sorted(training_paths)
        train_sigs = (list(ThreadPoolExecutor(max_workers=16).map(rgb_identity, sorted_train))
                      if len(sorted_train) > 256 else [rgb_identity(p) for p in sorted_train])
        for path, (size, digest) in zip(sorted_train, train_sigs):
            if (tuple(size), digest) in seen:
                raise ValueError(f'Learnability probe duplicates training pixels: {path}')

        self.pin = dict(spec_sha256=sha(spec_path), bank_sha256=sha(bank_path), images=pixels, cap=cap, endpoint=endpoint)
        self.run_dir = Path(run_dir)
        self.cap, self.endpoint, self.score = cap, endpoint, score

    def _measure(self, solver, adapter):
        rows = []
        for item in self.items:
            with Image.open(item['image_path']) as opened:
                rollout, = solver.core.rollouts(adapter, opened.convert('RGB'), item['question'], 1,
                                                max_new_tokens=self.cap, sample=False)
            credit, _ = self.score(rollout, item['answer_type'], item['answers'][0])
            rows.append(dict(qid=item['qid'], kind=item['kind'], family=item.get('family', item['kind']),
                             correct=credit, cut=not rollout.finished))
        return rows

    @staticmethod
    def _family_headrooms(rows):
        by_fam = {}
        for r in rows:
            by_fam.setdefault(r.get('family', r['kind']), []).append(r['correct'])
        return {f: round((len(v) - sum(v)) / len(v), 4) for f, v in sorted(by_fam.items())}

    def _write(self, path, value):
        with NamedTemporaryFile(mode='w', dir=self.run_dir, prefix='.probe-', delete=False) as tmp:
            json.dump(dict(pin=self.pin, **value), tmp, indent=2, allow_nan=False)
            tmp.write('\n')
        Path(tmp.name).replace(path)

    def _read(self, path):
        data = json.loads(path.read_text())
        if data['pin'] != json.loads(json.dumps(self.pin)):
            raise ValueError('Learnability probe changed within the run')
        return data

    def preflight(self, solver, start_step):
        path = self.run_dir / 'learnability_step_00000.json'
        if path.is_file():
            base = self._read(path)
        else:
            if start_step:
                raise ValueError('The step-0 learnability measurement is missing')
            rows = self._measure(solver, None)
            target = [r['correct'] for r in rows if r['kind'] == self.kind]
            headroom = (len(target) - sum(target)) / len(target)
            fam_hr = self._family_headrooms(rows)
            fam_ok = all(hr >= self.per_family_min_headroom or math.isclose(hr, self.per_family_min_headroom)
                         for hr in fam_hr.values())
            feasible = (headroom >= self.min_gain or math.isclose(headroom, self.min_gain)) and fam_ok
            base = dict(rows=rows, headroom=headroom, by_family_headroom=fam_hr, feasible=feasible)
            self._write(path, base)
        if not base['feasible']:
            raise SystemExit(f"[Learnability] {self.kind} headroom {base['headroom']:.3f} "
                             f"(by_family={base.get('by_family_headroom')}) fails feasibility gate")
        self.baseline = base['rows']
        print(f"[Learnability] Step 0 {self.kind} headroom {base['headroom']:.3f} "
              f"by_family={base.get('by_family_headroom')}", flush=True)

    def finish(self, solver):
        checkpoint = self.run_dir / f'step_{self.endpoint:05d}'
        if not (checkpoint / 'SAVE_OK').is_file():
            raise FileNotFoundError(f'Missing final checkpoint for the learnability result: {checkpoint}')
        path = self.run_dir / f'learnability_step_{self.endpoint:05d}.json'
        if path.is_file():
            result = self._read(path)
        else:
            rows = self._measure(solver, solver.adapter_name)
            pairs = list(zip(rows, self.baseline, strict=True))
            target = [(a, b) for a, b in pairs if a['kind'] == self.kind]
            gain = sum(a['correct'] - b['correct'] for a, b in target) / len(target)
            cut_increase = sum(a['cut'] - b['cut'] for a, b in pairs) / len(pairs)
            by_fam_gain = {}
            for a, b in pairs:
                f = a.get('family', a['kind'])
                by_fam_gain.setdefault(f, []).append(a['correct'] - b['correct'])
            by_fam_gain = {f: round(sum(v) / len(v), 4) for f, v in sorted(by_fam_gain.items())}
            learns = gain >= self.min_gain or math.isclose(gain, self.min_gain)
            stable = cut_increase <= self.max_cut_increase or math.isclose(cut_increase, self.max_cut_increase)
            result = dict(rows=rows, gain=gain, cut_increase=cut_increase, by_family_gain=by_fam_gain,
                          passed=learns and stable)
            self._write(path, result)
        print(f"[Learnability] {'PASS' if result['passed'] else 'FAIL'} at step {self.endpoint}: "
              f"{self.kind} gain {result['gain']:+.3f}, cut increase {result['cut_increase']:+.3f}, "
              f"by_family={result.get('by_family_gain')}", flush=True)
