from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import statistics
KIT = Path(__file__).resolve().parent
FULL = ['ours', 'm2step', 'm3siso', 'm3mimo', 'tfpp']
NAMES = {'ours': 'ESSH T10', 'm2step': 'Mamba-2 + FFN', 'm3siso': 'Mamba-3 SISO + FFN', 'm3mimo': 'Mamba-3 MIMO + FFN', 'tfpp': 'Transformer++'}
TIERS = [f'T{i}' for i in range(1, 10)]
for t in TIERS:
    NAMES['ours_' + t] = 'ESSH ' + t
V2NAME = {'large_essh_T10': 'ours', 'm2step': 'm2step', 'm3siso': 'm3siso', 'm3mimo': 'm3mimo', 'tfpp': 'tfpp'}
V2NAME.update({f'large_essh_{t}': 'ours_' + t for t in TIERS})
BATCHES = [1, 16, 128, 512]
LENGTHS = [2048, 8192, 32768, 131072]
DEVICE_ORDER = ['A100', 'H200', 'B300']

def med(xs):
    return statistics.median(xs) if xs else None

class Run:

    def __init__(self, tag, device, partial=False):
        self.tag, self.device, self.partial = (tag, device, partial)
        self.decode = defaultdict(dict)
        self.prefill = defaultdict(dict)
        self.statekv = {}
        self.meta = {}
        self.gate_failed = set()

    @property
    def label(self):
        return f'{self.device} DRY RUN ({self.tag})' if self.partial else self.device if self.tag == self.device else f'{self.device} [{self.tag}]'

    def decode_cell(self, model, batch, compiled=True, field='graph'):
        cells = self.decode.get((model, batch, compiled), {})
        if not cells:
            return None
        statuses = [c['status'] for c in cells.values()]
        if all((s == 'OOM' for s in statuses)):
            return dict(value='OOM', n=len(cells))
        vals = [c[field] for c in cells.values() if c['status'] == 'ok' and c.get(field) is not None]
        if not vals:
            return dict(value='err', n=len(cells))
        out = dict(value=med(vals), n=len(vals), sessions=vals)
        if len(vals) != len(cells):
            out['mixed'] = statuses
        if model in self.gate_failed:
            out['gate_failed'] = True
        return out

    def prefill_cell(self, model, length, policy='compiled', field='ms'):
        cells = self.prefill.get((model, policy, length), {})
        if not cells:
            return None
        statuses = [c['status'] for c in cells.values()]
        if all((s == 'OOM' for s in statuses)):
            return dict(value='OOM', n=len(cells))
        vals = [c[field] for c in cells.values() if c['status'] == 'ok' and c.get(field) is not None]
        if not vals:
            return dict(value='err' if 'numerical_check_failed' not in statuses else 'check', n=len(cells))
        return dict(value=med(vals), n=len(vals), sessions=vals)

def load_run(d):
    run = None
    for f in sorted((d / 'decode').glob('*.json')):
        j = json.loads(f.read_text())
        if run is None:
            kit = j.get('kit', {})
            run = Run(d.name, kit.get('device') or d.name, bool(kit.get('partial_device')))
            run.meta['decode_gpu'] = j.get('gpu')
            run.meta['torch'] = j.get('torch')
        s = j.get('session')
        for r in j.get('rows', []):
            key = (r['model'], r['batch'], r['compile'])
            if s in run.decode[key]:
                continue
            run.decode[key][s] = dict(status=r.get('status'), graph=r.get('graph', {}).get('median_ms'), eager=r.get('eager', {}).get('median_ms'), kernels=r.get('profile', {}).get('kernels_per_step'), statekv=r.get('state_and_kv_bytes_per_sequence'), params=r.get('params'))
        if j.get('fp32_gate'):
            run.meta.setdefault('fp32_gate', {})[s] = j['fp32_gate'].get('pass')
            for lab, g in j['fp32_gate'].get('models', {}).items():
                if not g.get('pass'):
                    run.gate_failed.add(lab)
            if not j['fp32_gate'].get('fused_sequence_gate', {}).get('pass', True):
                run.gate_failed.update((k for k in NAMES if k.startswith('ours')))
    for f in sorted((d / 'large_prefill').glob('*_s[0-9].json')):
        j = json.loads(f.read_text())
        if 'design' not in j:
            continue
        de = j['design']
        if run is None:
            run = Run(d.name, de['device'], bool(j.get('meta', {}).get('partial_device')))
        if de.get('smoke'):
            continue
        run.partial = run.partial or bool(j.get('meta', {}).get('partial_device'))
        m = j.get('measurement', {})
        run.prefill[V2NAME.get(de['model'], de['model']), de['policy'], de['value']][de['session']] = dict(status=j.get('status'), ms=m.get('median_ms'), peak=m.get('steady_peak_bytes'))
    sk = d / 'statekv.json'
    if sk.exists():
        j = json.loads(sk.read_text())
        if run is None:
            run = Run(d.name, d.name)
        for r in j.get('rows', []):
            run.statekv[r['model']] = r['state_and_kv_bytes_per_sequence']
    return run

def load_a100(path):
    ref = json.loads(path.read_text())
    run = Run('A100', 'A100')
    run.meta['source'] = 'reference/a100_reference.json'
    for c in ref['decode_sym']:
        sess = c['session_ms']
        for i, v in enumerate(sess):
            run.decode[c['model'], c['batch'], c['compile']][i + 1] = dict(status='ok', graph=v, eager=None, kernels=c.get('kernels_per_step'), statekv=c.get('state_and_kv_bytes_per_sequence'))
        if not sess and c['statuses'] and all((s == 'OOM' for s in c['statuses'])):
            for i, s in enumerate(c['statuses']):
                run.decode[c['model'], c['batch'], c['compile']][i + 1] = dict(status='OOM', graph=None)
        if c['batch'] == 1 and c['compile'] and c.get('state_and_kv_bytes_per_sequence'):
            run.statekv.setdefault(c['model'], c['state_and_kv_bytes_per_sequence'])
    for c in ref['prefill']:
        name = V2NAME.get(c['model'], c['model'])
        for i, v in enumerate(c.get('session_ms', [])):
            run.prefill[name, c['policy'], c['value']][i + 1] = dict(status='ok', ms=v, peak=c.get('peak_bytes'))
        if not c.get('session_ms'):
            run.prefill[name, c['policy'], c['value']][1] = dict(status=c['statuses'][0], ms=None, peak=None)
    for c in ref.get('decode_v2', []):
        if c['phase'] == 'decode' and c['value'] == 1 and c.get('persistent_bytes_per_sequence'):
            run.statekv.setdefault(V2NAME.get(c['model'], c['model']), c['persistent_bytes_per_sequence'])
    return run

def fmt(cell, digits=2, scale=1.0):
    if cell is None:
        return '-'
    v = cell['value']
    if isinstance(v, str):
        return v
    s = f'{v * scale:.{digits}f}'
    if cell.get('n', 3) != 3:
        s += f" (n={cell['n']})"
    if cell.get('mixed'):
        s += '*'
    if cell.get('gate_failed'):
        s += ' !gate'
    return s

def ktok(cell, length):
    if cell is None or isinstance(cell['value'], str):
        return cell
    return dict(cell, value=length / cell['value'])

def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(('---' for _ in header)) + '|']
    out += ['| ' + ' | '.join((str(x) for x in r)) + ' |' for r in rows]
    return '\n'.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=KIT / 'results')
    ap.add_argument('--reference', type=Path, default=KIT / 'reference')
    ap.add_argument('--out', type=Path, default=KIT / 'results' / 'tables')
    a = ap.parse_args()
    runs = []
    a100 = a.reference / 'a100_reference.json'
    if a100.exists():
        runs.append(load_a100(a100))
    for d in sorted((p for p in a.results.iterdir() if p.is_dir() and (not p.name.startswith('.')) and (p.name != 'tables'))):
        r = load_run(d)
        if r is not None:
            runs.append(r)
    runs.sort(key=lambda r: (r.partial, DEVICE_ORDER.index(r.device) if r.device in DEVICE_ORDER else 9, r.tag))
    paper = json.loads((a.reference / 'paper_submitted.json').read_text()) if (a.reference / 'paper_submitted.json').exists() else {}
    a.out.mkdir(parents=True, exist_ok=True)
    md, summary, cells_csv = ([], {}, [])
    md.append('# Aggregated results\n')
    md.append("Decode: ms per step, CUDA-graph replay, 2K cache, every model torch.compile'd, median over sessions. Prefill: batch one, full logits. `(n=k)`: fewer than three sessions; `*`: some sessions failed; `!gate`: the model failed the FP32 gate in this run (do not use); DRY RUN columns come from a partial GPU and are functional checks only.\n")
    md.append('Runs: ' + '; '.join((f'**{r.label}**' + (f" (torch {r.meta.get('torch')})" if r.meta.get('torch') else '') for r in runs)) + '\n')
    md.append('## 1. Decode, every model compiled + CUDA graphs\n')
    for r in runs:
        rows = []
        for m in FULL:
            cells = [r.decode_cell(m, b) for b in BATCHES]
            k = r.decode_cell(m, 1)
            kern = r.decode.get((m, 1, True), {})
            kv = [c.get('kernels') for c in kern.values() if c.get('kernels') is not None]
            rows.append([NAMES[m]] + [fmt(c) for c in cells] + [f'{med(kv):.0f}' if kv else '-'])
            for b, c in zip(BATCHES, cells):
                if c:
                    summary.setdefault(r.label, {}).setdefault('decode_compiled_ms', {})[f'{m}|B{b}'] = c
        if any((any((x != '-' for x in row[1:])) for row in rows)):
            md.append(f'### {r.label}\n')
            md.append(md_table(['Model', 'B=1', 'B=16', 'B=128', 'B=512', 'kernels/step B=1'], rows) + '\n')
            ratio_rows = []
            for m in FULL[1:]:
                rr = []
                for b in BATCHES:
                    x, e = (r.decode_cell(m, b), r.decode_cell('ours', b))
                    rr.append(f"{x['value'] / e['value']:.2f}x" if x and e and (not isinstance(x['value'], str)) and (not isinstance(e['value'], str)) else x['value'] if x and isinstance(x['value'], str) else '-')
                ratio_rows.append([NAMES[m] + ' / ESSH'] + rr)
            md.append(md_table(['latency ratio', 'B=1', 'B=16', 'B=128', 'B=512'], ratio_rows) + '\n')
            ctrl = [[NAMES[m] + ' (unmerged FFN)'] + [fmt(r.decode_cell(m + '_orig', b)) for b in BATCHES] for m in FULL[1:]]
            if any((any((x != '-' for x in row[1:])) for row in ctrl)):
                md.append('Unmerged gate/up controls (compiled):\n\n' + md_table(['Model', 'B=1', 'B=16', 'B=128', 'B=512'], ctrl) + '\n')
            nat = [[NAMES[m] + ' (native step)'] + [fmt(r.decode_cell(m, b, False)) for b in BATCHES] for m in FULL]
            if any((any((x != '-' for x in row[1:])) for row in nat)):
                md.append('Native (not compiled) step, CUDA graphs:\n\n' + md_table(['Model', 'B=1', 'B=16', 'B=128', 'B=512'], nat) + '\n')
            ecells = [(r.decode_cell(m, 1, False, 'eager'), r.decode_cell(m, 1, True, 'eager')) for m in FULL]
            eag = [[NAMES[m], fmt(c1), fmt(c2)] for m, (c1, c2) in zip(FULL, ecells)]
            if any((c and (not isinstance(c.get('value'), str)) for pair in ecells for c in pair)):
                md.append('B=1 without CUDA graphs (the tables\' "Eager B=1" column): native step for every model, and the compiled step for every model:\n\n' + md_table(['Model', 'native, no graph', 'compiled, no graph'], eag) + '\n')
    md.append('## 2. ESSH tiers, decode compiled\n')
    tier_models = ['ours_' + t for t in TIERS] + ['ours']
    header = ['Tier'] + [f'{r.label} B={b}' for r in runs if r.tag != 'A100' for b in BATCHES if any((r.decode_cell(m, b) for m in tier_models[:-1]))]
    trows = []
    for m in tier_models:
        row = [NAMES[m] if m != 'ours' else 'ESSH T10']
        for r in runs:
            if r.tag == 'A100':
                continue
            for b in BATCHES:
                if any((r.decode_cell(x, b) for x in tier_models[:-1])):
                    row.append(fmt(r.decode_cell(m, b)))
        trows.append(row)
    if len(header) > 1:
        md.append(md_table(header, trows) + '\n')
        eruns = [r for r in runs if r.tag != 'A100' and any(((c := r.decode_cell(x, 1, False, 'eager')) and (not isinstance(c.get('value'), str)) for x in tier_models))]
        if eruns:
            md.append('Tiers at B=1 without CUDA graphs, native step for every tier (the "Eager B=1" column):\n\n' + md_table(['Tier'] + [f'{r.label} native eager B=1' for r in eruns], [[NAMES[m] if m != 'ours' else 'ESSH T10'] + [fmt(r.decode_cell(m, 1, False, 'eager')) for r in eruns] for m in tier_models]) + '\n')
    else:
        md.append('(no tier decode results yet)\n')
    for policy in ('compiled', 'native'):
        prows_any = False
        block = [f"## 3{('a' if policy == 'compiled' else 'b')}. Prefill, {policy} forward, batch one\n"]
        for r in runs:
            rows = []
            for m in tier_models + FULL[1:]:
                c = [r.prefill_cell(m, L, policy) for L in LENGTHS]
                if not any(c):
                    continue
                peak2, peak128 = (r.prefill_cell(m, 2048, policy, 'peak'), r.prefill_cell(m, 131072, policy, 'peak'))
                rows.append([NAMES[m]] + [fmt(ktok(x, L), 1) for x, L in zip(c, LENGTHS)] + [fmt(c[0], 1), fmt(peak2, 2, 1e-09), fmt(peak128, 2, 1e-09)])
                for L, x in zip(LENGTHS, c):
                    if x:
                        summary.setdefault(r.label, {}).setdefault(f'prefill_{policy}_ms', {})[f'{m}|L{L}'] = x
            if rows:
                prows_any = True
                block.append(f'### {r.label}\n')
                block.append(md_table(['Model', '2K ktok/s', '8K', '32K', '128K', '2K ms', 'peak GB 2K', 'peak GB 128K'], rows) + '\n')
        if prows_any:
            md += block
    md.append('## 4. Persistent state+KV per sequence at batch one, 2K context (MB, decimal)\n')
    srows = []
    pcol = paper.get('tab:sys-portability', {}).get('statekv_MB_B1', {})
    ptier = next((v for k, v in paper.items() if k.startswith('tab:main-tiers')), {})
    for m in tier_models + FULL[1:]:
        vals = []
        for r in runs:
            v = r.statekv.get(m)
            if v is None:
                c = r.decode.get((m, 1, True), {})
                v = next((x['statekv'] for x in c.values() if x.get('statekv')), None)
            vals.append(f'{v / 1000000.0:.2f}' if v else '-')
        pv = (pcol.get(m) or {}).get('B300') or (ptier.get(m) or {}).get('statekv_MB')
        srows.append([NAMES[m]] + vals + [pv if pv is not None else '-'])
    md.append(md_table(['Model'] + [r.label for r in runs] + ['reference'], srows) + '\n')
    md.append('## 5. Cross-device table, 1.53B models\n')
    real = [r for r in runs if not r.partial]
    dry = [r for r in runs if r.partial]
    cols = real + dry
    crow = []
    for sec, fn in [('graph decode B=1 (ms)', lambda r, m: fmt(r.decode_cell(m, 1))), ('graph decode B=128 (ms)', lambda r, m: fmt(r.decode_cell(m, 128))), ('graph decode B=512 (ms)', lambda r, m: fmt(r.decode_cell(m, 512))), ('prefill 2K, compiled (ktok/s)', lambda r, m: fmt(ktok(r.prefill_cell(m, 2048), 2048), 1)), ('prefill 128K, compiled (ktok/s)', lambda r, m: fmt(ktok(r.prefill_cell(m, 131072), 131072), 1)), ('prefill 2K, native (ktok/s)', lambda r, m: fmt(ktok(r.prefill_cell(m, 2048, 'native'), 2048), 1)), ('prefill 128K, native (ktok/s)', lambda r, m: fmt(ktok(r.prefill_cell(m, 131072, 'native'), 131072), 1)), ('state+KV B=1 (MB)', lambda r, m: f'{r.statekv[m] / 1000000.0:.2f}' if r.statekv.get(m) else '-')]:
        crow.append([f'**{sec}**'] + [''] * len(cols))
        for m in FULL:
            crow.append([NAMES[m]] + [fn(r, m) for r in cols])
    md.append(md_table(['Measurement / model'] + [r.label for r in cols], crow) + '\n')

    def add(table, row, col, device, paper_v, cell, unit, policy, note=''):
        if cell is None:
            return
        v = cell['value']
        cells_csv.append(dict(table=table, row=NAMES.get(row, row), column=col, device=device, paper_value=paper_v, new_value=round(v, 4) if isinstance(v, float) else v, unit=unit, sessions=cell.get('n'), policy=policy, note=note))
    by_dev = {r.device: r for r in real}
    for dev, tab_d, tab_p in (('B300', 'tab:sys-b300-decode', 'tab:sys-b300-prefill'), ('H200', 'tab:sys-h200', 'tab:sys-h200-prefill')):
        r = by_dev.get(dev)
        if r is None:
            continue
        for m, pv in paper.get(tab_d, {}).items():
            for b in BATCHES:
                add(tab_d, m, f'B={b}', dev, pv.get(f'B{b}'), r.decode_cell(m, b), 'ms', 'compiled+graph', '' if m in FULL[1:] else '')
            add(tab_d, m, 'Eager B=1', dev, pv.get('eager_B1'), r.decode_cell(m, 1, False, 'eager'), 'ms', 'native (not compiled), no graph', 'every model uncompiled')
        for m, pv in paper.get(tab_p, {}).items():
            for L in LENGTHS:
                add(tab_p, m, f'{L // 1024}K ktok/s', dev, pv.get(f'ktok_{L}'), ktok(r.prefill_cell(m, L), L), 'ktok/s', 'compiled')
            add(tab_p, m, '2K ms', dev, pv.get('ms_2048'), r.prefill_cell(m, 2048), 'ms', 'compiled')
            add(tab_p, m, 'peak GB 2K', dev, pv.get('peak_GB_2048'), (lambda c: c and dict(c, value=c['value'] / 1000000000.0 if not isinstance(c['value'], str) else c['value']))(r.prefill_cell(m, 2048, 'compiled', 'peak')), 'GB', 'compiled')
            add(tab_p, m, 'peak GB 128K', dev, pv.get('peak_GB_131072'), (lambda c: c and dict(c, value=c['value'] / 1000000000.0 if not isinstance(c['value'], str) else c['value']))(r.prefill_cell(m, 131072, 'compiled', 'peak')), 'GB', 'compiled')
    port = paper.get('tab:sys-portability', {})
    for dev in ('H200', 'B300'):
        r = by_dev.get(dev)
        if r is None:
            continue
        for sec, b in (('decode_B1', 1), ('decode_B128', 128), ('decode_B512', 512)):
            for m, pv in port.get(sec, {}).items():
                add('tab:sys-portability', m, sec, dev, pv.get(dev), r.decode_cell(m, b), 'ms', 'compiled+graph (symmetric)')
        for sec, L in (('prefill_ktok_2048', 2048), ('prefill_ktok_131072', 131072)):
            for m, pv in port.get(sec, {}).items():
                add('tab:sys-portability', m, sec, dev, pv.get(dev), ktok(r.prefill_cell(m, L), L), 'ktok/s', 'compiled')
                add('tab:sys-portability', m, sec + ' (native)', dev, pv.get(dev), ktok(r.prefill_cell(m, L, 'native'), L), 'ktok/s', 'native')
        for m, pv in port.get('statekv_MB_B1', {}).items():
            if r.statekv.get(m):
                add('tab:sys-portability', m, 'statekv_MB_B1', dev, pv.get(dev), dict(value=r.statekv[m] / 1000000.0, n=1), 'MB', 'bytes of cache tensors')
    r = by_dev.get('B300')
    if r is not None:
        for m, pv in ptier.items():
            add('tab:main-tiers', m, 'decode ms B=1', 'B300', pv.get('decode_ms_B1'), r.decode_cell(m, 1), 'ms', 'compiled+graph')
            add('tab:main-tiers', m, 'prefill ktok/s 2K', 'B300', pv.get('prefill_ktok_2048'), ktok(r.prefill_cell(m, 2048), 2048), 'ktok/s', 'compiled')
            if r.statekv.get(m):
                add('tab:main-tiers', m, 'memory MB', 'B300', pv.get('statekv_MB'), dict(value=r.statekv[m] / 1000000.0, n=1), 'MB', 'bytes')
    if cells_csv:
        with (a.out / 'paper_cells.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cells_csv[0]))
            w.writeheader()
            w.writerows(cells_csv)
        md.append(f'## 6. Cell map\n\n{len(cells_csv)} cells: `paper_cells.csv`.\n')
    else:
        md.append('')
    if dry:
        md.append('\n**DRY RUN columns** (' + ', '.join((r.tag for r in dry)) + ') check that the drivers run end to end on a partial GPU; their numbers are not comparable with whole-GPU timings.\n')
    (a.out / 'tables.md').write_text('\n'.join(md) + '\n')
    (a.out / 'summary.json').write_text(json.dumps(dict(runs=[dict(tag=r.tag, device=r.device, partial=r.partial, meta=r.meta) for r in runs], medians=summary), indent=1, default=str))
    print(f"wrote {a.out / 'tables.md'}, summary.json" + (', paper_cells.csv' if cells_csv else ''))
if __name__ == '__main__':
    main()
