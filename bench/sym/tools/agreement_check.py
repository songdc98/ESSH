import glob
import json
import os
import re
import sys
from collections import defaultdict
res, out_path = sys.argv[1:3]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 1.05

def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None
dec = defaultdict(dict)
for f in glob.glob(os.path.join(res, 'decode', '*.json')):
    d = load(f)
    if not d:
        continue
    s = d.get('session')
    for r in d.get('rows', []):
        if r.get('status') == 'ok' and 'graph' in r and ('model' in r):
            v = r['graph']['median_ms'] if r['compile'] else r['eager']['median_ms']
            dec[r['model'], r['batch'], bool(r['compile'])][s] = v
pre = defaultdict(dict)
for f in glob.glob(os.path.join(res, 'large_prefill', '*_prefill_*_s[0-9].json')):
    d = load(f)
    if not d or d.get('status') != 'ok':
        continue
    g = d.get('design', {})
    s = int(re.search('_s(\\d)\\.json$', f).group(1))
    pre[g.get('model'), g.get('policy'), g.get('value')][s] = d['measurement']['median_ms']
d370 = defaultdict(dict)
for f in glob.glob(os.path.join(res, 'decode370', 'sym370_*session*.json')):
    d = load(f)
    if not d:
        continue
    s = d.get('session')
    for r in d.get('rows', []):
        if r.get('status') == 'ok':
            v = r['graph']['median_ms'] if r['policy'] == 'compiled' else r['eager']['median_ms']
            d370[r['family'], r['cap'], r['batch'], r['policy']][s] = v

def disagree(cells):
    rows = []
    for key, by_s in sorted(cells.items(), key=lambda kv: str(kv[0])):
        first = [by_s[s] for s in (1, 2, 3) if s in by_s]
        if len(first) == 3 and max(first) / min(first) > thr and (not {4, 5} <= set(by_s)):
            rows.append(list(key) + [round(max(first) / min(first), 4)])
    return rows
out = dict(threshold=thr, decode=disagree(dec), prefill=disagree(pre), decode370=disagree(d370), checked=dict(decode=sum((len([s for s in v if s in (1, 2, 3)]) == 3 for v in dec.values())), prefill=sum((len([s for s in v if s in (1, 2, 3)]) == 3 for v in pre.values())), decode370=sum((len([s for s in v if s in (1, 2, 3)]) == 3 for v in d370.values()))))
json.dump(out, open(out_path, 'w'), indent=1)
print(f"[agreement] three-session cells checked: {out['checked']}; sessions 4-5 needed for {len(out['decode'])} decode, {len(out['prefill'])} prefill, {len(out['decode370'])} 370M cells (max/min > {thr})")
for kind in ('decode', 'prefill', 'decode370'):
    for row in out[kind]:
        print(f'  - {kind} {row[:-1]}: max/min {row[-1]}')
