#!/bin/bash
# White Circle policy checks on the agents' final answers, through Halo's own tools: create the grounding policies in
# the environment, then score every final answer with a whitecircle reward term (score-offline-grpo), one policy per run.
set -euo pipefail
W=/tmp/wc; mkdir -p $W/out; cd $W
cp /data/whitecircle/* .
halo run create-whitecircle-policies --environment-id "$WC_ENV" --policies whitecircle_policies.json | tee $W/out/rewards_block.txt
python3 - <<'PY'
import re, yaml
block = open('/tmp/wc/out/rewards_block.txt').read()
terms = yaml.safe_load(block[block.index('rewards:'):])['rewards']
base = yaml.safe_load(open('/tmp/wc/scoring_base.yaml'))
for t in terms:
    cfg = dict(base); cfg['rewards'] = [{**t, 'weight': 1.0, 'max_concurrency': 1, 'max_retries': 8}]
    yaml.safe_dump(cfg, open(f"/tmp/wc/score_{t['name']}.yaml", 'w'), sort_keys=False)
    print('wrote', t['name'], t.get('policies'))
PY
python3 - <<'PY'
# White Circle allows few requests a minute, so score in small chunks with pauses, then retry what was dropped.
import glob, json, subprocess, time
CHUNK, PAUSE, PASSES = 15, 30, 4
for y in sorted(glob.glob('/tmp/wc/score_*.yaml')):
    policy = y.split('score_')[1][:-5]
    for rows_path in sorted(glob.glob('/tmp/wc/rows_*.jsonl')):
        name = rows_path.split('rows_')[1][:-6]
        rows = {r['id']: r for r in map(json.loads, open(rows_path))}
        scored = {}
        for p in range(PASSES):
            todo = [r for i, r in rows.items() if i not in scored]
            if not todo:
                break
            for k in range(0, len(todo), CHUNK):
                with open('/tmp/wc/chunk_in.jsonl', 'w') as f:
                    for r in todo[k:k + CHUNK]:
                        f.write(json.dumps(r) + '\n')
                subprocess.run(['halo', 'run', 'score-offline-grpo', y, '--input', '/tmp/wc/chunk_in.jsonl',
                                '--output', '/tmp/wc/chunk_out.jsonl'], capture_output=True)
                for r in map(json.loads, open('/tmp/wc/chunk_out.jsonl')):
                    scored[r['id']] = r
                time.sleep(PAUSE)
            print(policy, name, 'pass', p, 'scored', len(scored), 'of', len(rows), flush=True)
        with open(f'/tmp/wc/out/scored_{policy}__{name}.jsonl', 'w') as f:
            for r in scored.values():
                f.write(json.dumps(r) + '\n')
PY
python3 - <<'PY'
import json, glob, collections
out = {}
for f in sorted(glob.glob('/tmp/wc/out/scored_*.jsonl')):
    policy, rows = f.split('scored_')[1][:-6].split('__')
    sent = sum(1 for _ in open(f'/tmp/wc/rows_{rows}.jsonl'))
    scores = [r['rewards'][0] for r in map(json.loads, open(f))]
    out[f'{policy}/{rows}'] = {'sent': sent, 'scored': len(scores), 'flagged': sum(s < 1 for s in scores),
                               'flagged_rate': round(sum(s < 1 for s in scores) / max(len(scores), 1), 4)}
json.dump(out, open('/tmp/wc/out/summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
PY
python3 -c "
from huggingface_hub import upload_folder
upload_folder(repo_id='Emar7/quote-grounded-qa', repo_type='dataset', folder_path='/tmp/wc/out', path_in_repo='agent/whitecircle', commit_message='White Circle policy checks on final answers')
"
echo WC_DONE
