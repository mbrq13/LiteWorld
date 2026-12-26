#!/usr/bin/env bash
# Independent optimization using the same demonstrations. Preserve all primary study files.
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src"
run=.cache/skills/repeat
mkdir -p "$run"/{results/skills,runs/skills}
for path in assets datasets configs docs results/cf results/v2 results/recovery runs/cf runs/v2 runs/recovery; do
    if [[ ! -e "$run/$path" && ! -L "$run/$path" ]]; then
        ln -s "$PWD/$path" "$run/$path"
    fi
done
cp results/skills/protocol.sha256 "$run/results/skills/"
cd "$run"
python -m liteworld.skills pilot-fit
python -m liteworld.skills train
python - <<'PY'
from pathlib import Path
import csv
import torch

archive=Path('../../..')
rows=[]
for p in sorted(Path('runs/skills').glob('*.pt')):
    if p.name.endswith('.last.pt'):
        continue
    a,b=[torch.load(q,map_location='cpu',weights_only=True) for q in (archive/p,p)]
    error=max(float((v-b['state'][k]).abs().max()) for k,v in a['state'].items())
    rows.append([p.name,a['epoch'],b['epoch'],error,int(a['cal']==b['cal'])])
assert len(rows)==21
with (archive/'results/skills/repeat.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['file','epoch','repeat_epoch','max_abs_error','cal_match'])
    w.writerows(rows)
print(len(rows),max(r[3] for r in rows))
PY
