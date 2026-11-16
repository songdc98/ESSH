import argparse
import glob
import json
import os
import statistics
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=str(Path(__file__).resolve().parent / 'results'))
ap.add_argument('--out', default=None)
a = ap.parse_args()
res = Path(a.results)
out = Path(a.out) if a.out else res / 'tables'
out.mkdir(parents=True, exist_ok=True)
FAM = {'essh': 'ESSH (two-rate)', 'ffnonly': 'ESSH FFN-only export', 'matformer': 'MatFormer', 'matmamba': 'MatMamba'}
ESSH_T = {2: 'T1', 4: 'T2', 7: 'T3', 10: 'T4', 13: 'T5', 17: 'T6', 20: 'T7', 24: 'T8', 28: 'T9', 32: 'T10'}
COMP_T = ESSH_T

def med(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.median(xs), len(xs)) if xs else (None, 0)

def fmt(v, n, d=3):
    if v is None:
        return '-'
    s = f'{v:.{d}f}'
    return s if n >= 3 else f'{s} (n={n})'
md = ['# bench_final_1111: extra stages\n']
summary = {}
for tagdir in sorted((p for p in res.iterdir() if p.is_dir() and (not p.name.startswith('.')) and (p.name != 'tables'))):
    tag = tagdir.name
    files = sorted(glob.glob(str(tagdir / 'decode370' / 'sym370_*session*.json')))
    if files:
        cells = {}
        gpu = None
        partial = False
        for f in files:
            d = json.load(open(f))
            gpu = d.get('gpu')
            partial = partial or d.get('partial_device')
            for r in d['rows']:
                if r.get('status') != 'ok':
                    continue
                key = (r['family'], r['cap'], r['batch'], r['policy'])
                c = cells.setdefault(key, dict(graph=[], eager=[], params=r.get('params'), skv=r.get('state_and_kv_bytes_per_sequence'), k=r.get('k_channels'), ffn=r.get('ffn_width'), kern=[]))
                c['graph'].append(r['graph']['median_ms'])
                c['eager'].append(r['eager']['median_ms'])
                if r.get('profile'):
                    c['kern'].append(r['profile']['kernels_per_step'])
        md.append(f"## {tag}: 370M families, decode after a 2K context ({gpu}{(', PARTIAL DEVICE: not reportable' if partial else '')})\n")
        md.append('Every model compiled the same way (torch.compile on the whole step) with CUDA-graph replay; the native columns repeat the uncompiled step with and without graphs. ms per step, median over sessions.\n')
        md.append('| Family | Tier | Params (M) | channels / FFN | compiled+graph B=1 | native+graph B=1 | native eager B=1 | compiled+graph B=128 | state+KV (MB) | kernels/step |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        rows = []
        for fam in ('essh', 'ffnonly', 'matformer', 'matmamba'):
            caps = sorted({k[1] for k in cells if k[0] == fam})
            for cap in caps:
                cg = cells.get((fam, cap, 1, 'compiled'))
                nv = cells.get((fam, cap, 1, 'native'))
                big = cells.get((fam, cap, 128, 'compiled'))
                base = cg or nv or big
                if base is None:
                    continue
                t = (ESSH_T if fam in ('essh', 'ffnonly') else COMP_T).get(cap, f'cap {cap}')
                v1, n1 = med(cg['graph']) if cg else (None, 0)
                v2, n2 = med(nv['graph']) if nv else (None, 0)
                v3, n3 = med(nv['eager']) if nv else (None, 0)
                v4, n4 = med(big['graph']) if big else (None, 0)
                kk, _ = med(cg['kern']) if cg else (None, 0)
                shape = f"{base['k']} / {base['ffn']}" if base.get('k') else f"FFN {base['ffn']}" if base.get('ffn') else '-'
                md.append(f"| {FAM[fam]} | {t} | {base['params'] / 1000000.0:.1f} | {shape} | {fmt(v1, n1)} | {fmt(v2, n2)} | {fmt(v3, n3)} | {fmt(v4, n4)} | {base['skv'] / 1000000.0:.2f} | {('-' if kk is None else f'{kk:.0f}')} |")
                rows.append(dict(family=fam, tier=t, cap=cap, params=base['params'], compiled_graph_b1=v1, native_graph_b1=v2, native_eager_b1=v3, compiled_graph_b128=v4, statekv_bytes=base['skv'], sessions=n1))
        summary.setdefault(tag, {})['decode370'] = rows
        md.append('')
    rates = sorted(glob.glob(str(tagdir / 'train_tput' / '*.rate.json')))
    if rates:
        md.append(f'## {tag}: training throughput, every model with --compile-blocks (steps 20-35 of 40)\n')
        md.append('| Shape | Policy | Params (M) | B | A | ktok/s | peak GB |')
        md.append('|---|---|---|---|---|---|---|')
        rr = []
        for f in rates:
            d = json.load(open(f))
            p = d.get('params')
            md.append(f"| {d['tag'].rsplit('_', 1)[0]} | {d['policy']} | {('-' if p is None else f'{p / 1000000.0:.1f}')} | {d['batch_size']} | {d['grad_accum']} | {d['ktok_s_20_35']:.1f} | {d.get('peak_mem_gb') or '-'} |")
            rr.append(d)
        summary.setdefault(tag, {})['train_tput'] = rr
        md.append('')
    tfiles = sorted(glob.glob(str(tagdir / 'decode' / 'tiers_session*.json')))
    if tfiles:
        by_s = {}
        for f in sorted(glob.glob(str(tagdir / 'decode' / '*.json'))):
            try:
                dj = json.load(open(f))
            except (OSError, ValueError):
                continue
            for r in dj.get('rows', []):
                if not str(r.get('model', '')).startswith('ours_T') or r.get('batch') == 1 or (not r.get('compile')):
                    continue
                slot = by_s.setdefault((r['model'], r['batch']), {})
                if dj.get('session') not in slot:
                    slot[dj.get('session')] = (r.get('status'), (r.get('graph') or {}).get('median_ms'))
        cells = {}
        for key, slot in by_s.items():
            vals = [v for st, v in slot.values() if st == 'ok' and v is not None]
            if vals:
                cells[key] = vals
            elif any((st == 'OOM' for st, _ in slot.values())):
                cells[key] = []
        md.append(f'## {tag}: ESSH 1.53B tiers at larger batch (compiled+graph, ms per step)\n')
        bs = sorted({b for _, b in cells})
        md.append('| Tier | ' + ' | '.join((f'B={b}' for b in bs)) + ' |')
        md.append('|---|' + '---|' * len(bs))
        for m in sorted({m for m, _ in cells}, key=lambda x: int(x.split('T')[-1])):
            md.append(f'| {m} | ' + ' | '.join((fmt(*med(cells.get((m, b), [])), d=2) if cells.get((m, b)) else 'OOM' if (m, b) in cells else '-' for b in bs)) + ' |')
        md.append('')
    cfiles = sorted(glob.glob(str(tagdir / 'fusion_ctrl' / 'ctrl_session*.json')))
    if cfiles:
        cells, kern, numer = ({}, {}, None)
        for f in cfiles:
            d = json.load(open(f))
            numer = numer or d.get('numerics_fp32_B1')
            for r in d['rows']:
                key = (r['impl'], r['compile'], r['batch'])
                if r.get('status') == 'ok':
                    c = cells.setdefault(key, dict(graph=[], eager=[]))
                    c['graph'].append(r['graph']['median_ms'])
                    c['eager'].append(r['eager']['median_ms'])
                    if r.get('profile'):
                        kern.setdefault(key, []).append(r['profile']['kernels_per_step'])
                elif r.get('status') == 'OOM':
                    cells.setdefault(key, dict(graph=[], eager=[], oom=True))
        bs = sorted({k[2] for k in cells})
        md.append(f'## {tag}: fused-versus-unfused ESSH 1.53B control (ms per step; same model and weights)\n')
        md.append('fused = fused recurrent decoder; unfused = reference stepper (per-layer PyTorch ops). compiled = torch.compile on the whole step (the policy of every model in the main tables); native = no torch.compile. graph = CUDA-graph replay.\n')
        md.append('| Implementation | policy | ' + ' | '.join((f'graph B={b}' for b in bs)) + ' | eager B=1 | kernels/step B=1 |')
        md.append('|---|---|' + '---|' * (len(bs) + 2))
        summary.setdefault(tag, {})['fusion_ctrl'] = []
        for impl in ('fused', 'unfused'):
            for comp in (True, False):
                row = []
                for b in bs:
                    c = cells.get((impl, comp, b))
                    row.append('-' if c is None else 'OOM' if c.get('oom') and (not c['graph']) else fmt(*med(c['graph']), d=2))
                e = cells.get((impl, comp, 1))
                kk, _ = med(kern.get((impl, comp, 1), []))
                md.append(f"| {impl} | {('compiled' if comp else 'native')} | " + ' | '.join(row) + f" | {(fmt(*med(e['eager']), d=2) if e else '-')} | {('-' if kk is None else f'{kk:.0f}')} |")
                summary[tag]['fusion_ctrl'].append(dict(impl=impl, compiled=comp, graph_ms={b: med(cells[impl, comp, b]['graph'])[0] for b in bs if (impl, comp, b) in cells}, eager_b1=med(e['eager'])[0] if e else None, kernels_b1=kk))
        md.append(f'\nFP32 numerics (session 1, B=1): {numer}\n')
    sfiles = sorted(glob.glob(str(tagdir / 'shell370' / 'shell370_session*.json')))
    if sfiles:
        dec, fwd, trn, numer, meta = ({}, {}, [], {}, {})
        for f in sfiles:
            d = json.load(open(f))
            numer.update(d.get('numerics', {}))
            for r in d['rows']:
                if r.get('status') != 'ok':
                    continue
                key = (r['model'], r.get('cap'), r['batch'], r['compile'])
                meta[r['model'], r.get('cap')] = r.get('params')
                if r['part'] == 'decode':
                    c = dec.setdefault(key, dict(graph=[], eager=[], kern=[], skv=r.get('state_and_kv_bytes_per_sequence')))
                    c['graph'].append(r['graph']['median_ms'])
                    c['eager'].append(r['eager']['median_ms'])
                    if r.get('profile'):
                        c['kern'].append(r['profile']['kernels_per_step'])
                elif r['part'] == 'forward':
                    fwd.setdefault(key, []).append(r['median_ms'])
                else:
                    trn.append(r)
        NM = {'essh': 'ESSH', 'mamba3': 'Mamba-3 + SWA', 'transformer': 'Transformer++', 'legacy_mixer': 'original mixer', 'mamba3_aligned_nested': 'Head-nested Mamba-3 + SWA'}
        md.append(f'## {tag}: same-shell 370M models (22 x 512, SWA 12/17/21)\n')
        md.append('Decode after a 2K context, ms per step: compiled+graph for every model (merged gate/up FFN for the baselines, the ESSH decoder layout); native = uncompiled step without CUDA graph. The original mixer (LTI FFT convolution) has no recurrent decoding path.\n')
        bs = sorted({k[2] for k in dec if k[1] is None})
        md.append('| Model | Params (M) | ' + ' | '.join((f'B={b}' for b in bs)) + ' | native eager B=1 | kernels/step B=1 | state+KV (MB) |')
        md.append('|---|---|' + '---|' * (len(bs) + 3))
        for m in ('essh', 'mamba3', 'transformer'):
            if not any((k[0] == m for k in dec)):
                continue
            cells = [dec.get((m, None, b, True)) for b in bs]
            ne = dec.get((m, None, 1, False))
            kc = dec.get((m, None, 1, True))
            kk, _ = med(kc['kern']) if kc else (None, 0)
            skv = (kc or ne or {}).get('skv')
            md.append(f'| {NM[m]} | {(meta.get((m, None)) or 0) / 1000000.0:.2f} | ' + ' | '.join((fmt(*med(c['graph']), d=3) if c else '-' for c in cells)) + f" | {(fmt(*med(ne['eager']), d=3) if ne else '-')} | {('-' if kk is None else f'{kk:.0f}')} | {('-' if skv is None else f'{skv / 1000000.0:.2f}')} |")
        md.append('\nFull-sequence forward over 2048 tokens (full logits), ms (ktok/s):\n')
        md.append('| Model | B=1 compiled | B=1 native | B=8 compiled | B=8 native |')
        md.append('|---|---|---|---|---|')
        for m in ('essh', 'mamba3', 'transformer', 'legacy_mixer'):
            row = []
            for b in (1, 8):
                for c in (True, False):
                    v, n = med(fwd.get((m, None, b, c), []))
                    row.append('-' if v is None else f'{fmt(v, n, d=2)} ({b * 2048 / v:.0f})')
            if any((x != '-' for x in row)):
                md.append(f'| {NM[m]} | ' + ' | '.join(row) + ' |')
        if trn:
            md.append('\nTraining throughput (forward + CE + backward + AdamW, bf16 autocast, B=8 x 2048, whole model compiled; steps 10-29):\n')
            md.append('| Model | Params (M) | ktok/s | step ms | peak GB |')
            md.append('|---|---|---|---|---|')
            for r in sorted(trn, key=lambda r: r['model']):
                md.append(f"| {NM[r['model']]} | {r['params'] / 1000000.0:.2f} | {r['ktok_s']:.1f} | {r['step_ms_median']:.1f} | {r['peak_allocated_gib']:.1f} |")
        caps = sorted({k[1] for k in dec if k[0] == 'mamba3_aligned_nested'})
        if caps:
            md.append("\nHead-nested Mamba-3 + SWA, compiled+graph ms:\n")
            md.append('| Capacity | Params (M) | B=1 | B=128 | native eager B=1 | state+KV (MB) |')
            md.append('|---|---|---|---|---|---|')
            for cap in caps:
                c1 = dec.get(('mamba3_aligned_nested', cap, 1, True))
                c128 = dec.get(('mamba3_aligned_nested', cap, 128, True))
                ne = dec.get(('mamba3_aligned_nested', cap, 1, False))
                skv = (c1 or {}).get('skv')
                md.append(f"| {cap} | {(meta.get(('mamba3_aligned_nested', cap)) or 0) / 1000000.0:.2f} | {(fmt(*med(c1['graph']), d=3) if c1 else '-')} | {(fmt(*med(c128['graph']), d=3) if c128 else '-')} | {(fmt(*med(ne['eager']), d=3) if ne else '-')} | {('-' if skv is None else f'{skv / 1000000.0:.2f}')} |")
        md.append(f'\nNumerics (session 1, FP32): {numer}\n')
        summary.setdefault(tag, {})['shell370'] = dict(decode={f"{k[0]}|{k[1]}|B{k[2]}|{('c' if k[3] else 'n')}": dict(graph=med(v['graph'])[0], eager=med(v['eager'])[0], n=len(v['graph'])) for k, v in dec.items()}, forward={f"{k[0]}|B{k[2]}|{('c' if k[3] else 'n')}": med(v)[0] for k, v in fwd.items()}, train={r['model']: r['ktok_s'] for r in trn}, numerics=numer)
(out / 'extra_tables.md').write_text('\n'.join(md) + '\n')
(out / 'extra_summary.json').write_text(json.dumps(summary, indent=1))
print(f"wrote {out / 'extra_tables.md'}")
