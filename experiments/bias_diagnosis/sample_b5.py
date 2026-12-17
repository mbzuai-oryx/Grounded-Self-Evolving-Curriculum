"""B5 sample: logged EvoLMM training questions, stratified run x training third x agreement (5/5, 4/5, 3/5, <=2/5),
17 per cell (fewer if a cell is smaller), fixed seed. Last copy of each re-logged step.
    python3 experiments/bias_diagnosis/sample_b5.py runs/bias_diagnosis/evolmm_iterlogs > runs/bias_diagnosis/b5_items.json"""
import json, random, sys
from pathlib import Path
RUNS = {'q35': 'evolmm6k_q35_s42', 'q3vl': 'evolmm6k_q3vl_s42', 'q25': 'evolmm6k_q25_s42'}
PER, SEED = 17, 2026111002
stratum = lambda c: {5: '5/5', 4: '4/5', 3: '3/5'}.get(c, '<=2/5')
rng = random.Random(SEED); out = []
for k, d in RUNS.items():
    by = {}
    for l in open(Path(sys.argv[1]) / d / 'iter_log.jsonl'):
        r = json.loads(l); by[r['step']] = r
    steps = sorted(by); third = len(steps) // 3
    for t, part in enumerate((steps[:third], steps[third:2 * third], steps[2 * third:])):
        for s in ('5/5', '4/5', '3/5', '<=2/5'):
            cell = [x for x in part if stratum(by[x]['maj_count']) == s]
            for x in sorted(rng.sample(cell, min(PER, len(cell)))):
                r = by[x]
                out.append(dict(id=f'{k}:{x}', run=k, step=x, third=t, stratum=s, image_path=r['image_path'],
                                question=r['proposer_question'], answers=r['solver_answers_raw'], majority=r['maj_answer'],
                                maj_count=r['maj_count'], entropy=r['entropy_nats'], proposer_reward=r['proposer_reward_gauss']))
print(json.dumps(out))
print(len(out), file=sys.stderr)
