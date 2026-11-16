from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SHAPES = {'small': dict(B=8, L=2048, K=32, R=8, P=28, C=64), 'large': dict(B=4, L=2048, K=32, R=8, P=64, C=64)}
KNOBS = ('MS_SSD_FW_WARPS', 'MS_SSD_FW_STAGES', 'MS_SSD_FWB_WARPS', 'MS_SSD_FWB_STAGES', 'MS_SSD_BW_WARPS', 'MS_SSD_BW_STAGES', 'MS_SSD_BWA_WARPS', 'MS_SSD_BWA_STAGES', 'MS_SSD_BWA_PAR', 'MS_SSD_BWB_WARPS', 'MS_SSD_BWB_STAGES', 'MS_SSD_BWI_WARPS', 'MS_SSD_BWF_WARPS', 'MS_SSD_BWD_BAND', 'MS_SSD_FWD_BAND', 'MS_SSD_BAND_LOOP', 'MS_SSD_BAND_FUSEBUILD', 'MS_SSD_BAND_FUSECHAIN', 'MS_SSD_BAND_FIXUP')
EXPORT_ORDER = ('MS_SSD_FWD_BAND', 'MS_SSD_BWD_BAND', 'MS_SSD_FW_WARPS', 'MS_SSD_FW_STAGES', 'MS_SSD_FWB_WARPS', 'MS_SSD_FWB_STAGES', 'MS_SSD_BW_WARPS', 'MS_SSD_BW_STAGES', 'MS_SSD_BWB_WARPS', 'MS_SSD_BWB_STAGES', 'MS_SSD_BWA_PAR', 'MS_SSD_BWA_WARPS', 'MS_SSD_BWA_STAGES', 'MS_SSD_BWI_WARPS')
WARMUP, ITERS = (10, 50)
CACHE_FORMAT = 1

def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p
_SMEM_BY_CC = {(8, 0): 166912, (8, 6): 101376, (8, 9): 101376, (9, 0): 232448, (10, 0): 232448, (12, 0): 101376}

def device_facts(index: int=0) -> dict:
    import torch
    assert torch.cuda.is_available(), 'autotune needs a CUDA device'
    props = torch.cuda.get_device_properties(index)
    cc = (props.major, props.minor)
    facts = dict(name=torch.cuda.get_device_name(index), cc=f'{cc[0]}.{cc[1]}', sm=f'sm{cc[0]}{cc[1]}', sm_count=int(props.multi_processor_count), mem_gb=round(props.total_memory / 2 ** 30, 1), regs_per_sm=65536, max_threads_per_block=1024, warp_size=32, smem_per_block=_SMEM_BY_CC.get(cc, 101376), smem_source='table', torch=torch.__version__, triton='?')
    try:
        import triton
        facts['triton'] = triton.__version__
        drv = triton.runtime.driver.active
        dp = drv.utils.get_device_properties(index)
        if dp.get('max_shared_mem'):
            facts['smem_per_block'] = int(dp['max_shared_mem'])
            facts['smem_source'] = 'triton-driver'
        if dp.get('multiprocessor_count'):
            facts['sm_count'] = int(dp['multiprocessor_count'])
        if dp.get('max_num_regs'):
            facts['regs_per_sm'] = int(dp['max_num_regs'])
    except Exception as e:
        facts['triton_note'] = f'driver query unavailable: {type(e).__name__}'
    return facts

def facts_slug(facts: dict) -> str:
    name = re.sub('[^A-Za-z0-9]+', '_', facts['name']).strip('_').lower()
    return f"{name}_{facts['sm']}"

def tile_bytes(shape: dict) -> int:
    C = shape['C']
    PP = max(16, _next_pow2(min(shape['P'], 64)))
    return 4 * C * PP

def max_stages(facts: dict, shape: dict, cap: int=4) -> int:
    per_stage = tile_bytes(shape)
    n = facts['smem_per_block'] // max(1, per_stage)
    return max(1, min(cap, int(n)))

def max_warps(facts: dict, shape: dict) -> int:
    w = facts['max_threads_per_block'] // facts['warp_size']
    w = min(w, facts['regs_per_sm'] // (64 * facts['warp_size']))
    PP = max(16, _next_pow2(min(shape['P'], 64)))
    if facts['smem_per_block'] < 128 * 1024 and PP >= 64:
        w = min(w, 8)
    elif facts['smem_per_block'] < 128 * 1024:
        w = min(w, 16)
    return max(4, w)

def _warps_list(wmax: int, quick: bool):
    ws = [w for w in (4, 8, 16, 32) if w <= wmax]
    return ws[:3] if quick and len(ws) > 3 else ws

def _stages_list(smax: int, quick: bool):
    ss = list(range(1, smax + 1))
    return ss[:3] if quick else ss

def config_space(facts: dict, shape: dict, r_modes: int=8, quick: bool=False) -> dict:
    wmax, smax = (max_warps(facts, shape), max_stages(facts, shape))
    W, S = (_warps_list(wmax, quick), _stages_list(smax, quick))
    grid_ws = lambda wk, sk: [{wk: w, sk: s} for w in W for s in S]
    space = {'fwd_band': grid_ws('MS_SSD_FWB_WARPS', 'MS_SSD_FWB_STAGES'), 'fwd_plain': grid_ws('MS_SSD_FW_WARPS', 'MS_SSD_FW_STAGES'), 'bwd_plain': grid_ws('MS_SSD_BW_WARPS', 'MS_SSD_BW_STAGES')}
    if r_modes <= 8:
        space['bwd_band_B'] = grid_ws('MS_SSD_BWB_WARPS', 'MS_SSD_BWB_STAGES')
        gridA = [{'MS_SSD_BWA_PAR': 1, 'MS_SSD_BWA_WARPS': w, 'MS_SSD_BWA_STAGES': s} for w in W for s in S[:2]]
        gridA += [{'MS_SSD_BWA_PAR': 0, 'MS_SSD_BWA_WARPS': w, 'MS_SSD_BWA_STAGES': 1} for w in W]
        space['bwd_band_A'] = gridA
        space['bwd_band_I'] = [{'MS_SSD_BWI_WARPS': w} for w in (2, 4, 8, 16) if w <= wmax]
        if not quick:
            space['bwd_band_sched'] = [({}, 'v3_default'), ({'MS_SSD_BAND_FUSECHAIN': 0}, 'no_fusechain'), ({'MS_SSD_BAND_FUSEBUILD': 0}, 'no_fusebuild'), ({'MS_SSD_BAND_LOOP': 0}, 'loop-free')]
    return space

def space_size(space: dict) -> int:
    return sum((len(v) for v in space.values()))

def clear_knobs():
    for k in KNOBS:
        os.environ.pop(k, None)

def envset(d: dict):
    for k, v in d.items():
        os.environ[k] = str(v)

def fmt(env: dict) -> str:
    return ' '.join((f"{k.replace('MS_SSD_', '')}={v}" for k, v in env.items())) or '(defaults)'

def median_ms(fn, warmup=WARMUP, iters=ITERS):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted((s.elapsed_time(e) for s, e in ev))
    return (ts[iters // 2], ts[iters // 10], ts[9 * iters // 10])

def synthetic_params(dev, K, R, seed=20260904):
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    rho = torch.exp(-torch.nn.functional.softplus(torch.randn(K, R, generator=g) * 1.5 - 1.0)).to(dev)
    th = (torch.randn(K, R, generator=g) * 0.5).to(dev)
    cc = (torch.randn(K, R, generator=g) * 0.5).to(dev)
    cs = (torch.randn(K, R, generator=g) * 0.5).to(dev)
    return (rho, th, cc, cs)

def make_case(sh: dict, dev='cuda', seed=3):
    import torch
    B, L, K, R, P = (sh['B'], sh['L'], sh['K'], sh['R'], sh['P'])
    torch.manual_seed(seed)
    v = torch.randn(B, L, K, P, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (2.0 * torch.sigmoid(torch.randn(B, L, K, R, device=dev))).to(torch.bfloat16).requires_grad_()
    g = (2.0 * torch.sigmoid(torch.randn(B, L, K, R, device=dev))).to(torch.bfloat16).requires_grad_()
    ck = (0.02 + 0.1 * torch.rand(B, L, K, R, device=dev)).requires_grad_()
    dy = torch.randn(B, L, K, P, device=dev, dtype=torch.bfloat16)
    rho, th, cc, cs = synthetic_params(dev, K, R)
    leaves = (v, w, g, ck, rho.requires_grad_(), th.requires_grad_(), cc.requires_grad_(), cs.requires_grad_())
    return (leaves, dy)

class Sweep:

    def __init__(self, budget_s: float, log=print):
        self.t0 = time.perf_counter()
        self.budget_s = budget_s
        self.rows = []
        self.log = log

    def left(self) -> float:
        return self.budget_s - (time.perf_counter() - self.t0)

    def time_cfg(self, fn, base, env):
        import torch
        clear_knobs()
        envset(base)
        envset(env)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        comp = time.perf_counter() - t0
        med, p10, p90 = median_ms(fn)
        return (med, p10, p90, comp)

    def run(self, shape_name, kernel, fn, base, grid, tags=None):
        import torch
        rows = []
        for i, env in enumerate(grid):
            tag = tags[i] if tags else None
            if self.left() <= 0:
                self.log(f'[budget] skipping rest of {shape_name}/{kernel}')
                break
            row = dict(shape=shape_name, kernel=kernel, base=dict(base), env=dict(env), tag=tag)
            try:
                med, p10, p90, comp = self.time_cfg(fn, base, env)
                row.update(ms=med, p10=p10, p90=p90, compile_s=round(comp, 2), ok=True)
                self.log(f'[{shape_name} {kernel}] {tag or fmt(env)}: {med:8.3f} ms (p10 {p10:.3f} / p90 {p90:.3f}, compile {comp:5.1f}s)')
            except Exception as e:
                torch.cuda.empty_cache()
                row.update(ms=None, ok=False, err=f'{type(e).__name__}: {e}'[:400])
                self.log(f"[{shape_name} {kernel}] {tag or fmt(env)}: FAIL {row['err'][:140]}")
            rows.append(row)
            self.rows.append(row)
        return rows

def best_of(rows):
    ok = [r for r in rows if r.get('ok')]
    return min(ok, key=lambda r: r['ms']) if ok else None

def tune_shape(name: str, facts: dict, sweep: Sweep, r_modes: int=8, quick: bool=False, log=print) -> dict:
    import torch
    from ms_ssd_bwd import MsSsdFn
    sh = SHAPES[name]
    space = config_space(facts, sh, r_modes, quick)
    leaves, dy = make_case(sh, 'cuda')
    C = sh['C']
    log(f'===== shape {name}: {sh} configs={space_size(space)} =====')
    out = dict(shape=sh, space_size=space_size(space))

    def fwd():
        return MsSsdFn.apply(*leaves, C, 'ieee')
    r = sweep.run(name, 'reference', fwd, {}, [{}], tags=['code-default fwd'])
    out['fwd_default'] = r[0] if r else None
    out['fwd_band'] = best_of(sweep.run(name, 'fwd_band', fwd, dict(MS_SSD_FWD_BAND=1), space['fwd_band']))
    out['fwd_plain'] = best_of(sweep.run(name, 'fwd_plain', fwd, dict(MS_SSD_FWD_BAND=0), space['fwd_plain']))
    clear_knobs()
    envset(dict(MS_SSD_FWD_BAND=1))
    y = fwd()

    def bwd():
        torch.autograd.grad(y, leaves, dy, retain_graph=True)
    r = sweep.run(name, 'reference', bwd, {}, [{}], tags=['code-default bwd'])
    out['bwd_default'] = r[0] if r else None
    if 'bwd_band_B' in space:
        bb = dict(MS_SSD_FWD_BAND=1, MS_SSD_BWD_BAND=1)
        band_best = None
        for phase in ('bwd_band_B', 'bwd_band_A', 'bwd_band_I'):
            if phase == 'bwd_band_I' and str(bb.get('MS_SSD_BWA_PAR', 1)) == '0':
                continue
            b = best_of(sweep.run(name, phase, bwd, bb, space[phase]))
            if b and (band_best is None or b['ms'] < band_best['ms']):
                bb = dict(bb, **b['env'])
                band_best = b
        if 'bwd_band_sched' in space:
            sched = space['bwd_band_sched']
            b = best_of(sweep.run(name, 'bwd_band_sched', bwd, bb, [s[0] for s in sched], tags=[s[1] for s in sched]))
            if b and (band_best is None or b['ms'] < band_best['ms']):
                bb = dict(bb, **b['env'])
                band_best = b
        out['bwd_band'] = dict(env={k: v for k, v in bb.items() if k != 'MS_SSD_FWD_BAND'}, ms=(band_best or {}).get('ms'), tag=(band_best or {}).get('tag'))
    else:
        out['bwd_band'] = None
        log(f'[{name}] r_modes={r_modes} > 8: band backward not admissible')
    out['bwd_plain'] = best_of(sweep.run(name, 'bwd_plain', bwd, dict(MS_SSD_BWD_BAND=0), space['bwd_plain']))
    del y, leaves, dy
    torch.cuda.empty_cache()
    clear_knobs()
    return out

def pick_env(o: dict) -> dict:
    env = {}
    fb, fp = (o.get('fwd_band'), o.get('fwd_plain'))
    if fp:
        env.update(fp['env'])
    if fb:
        env.update(fb['env'])
    env['MS_SSD_FWD_BAND'] = 1 if fb and (not fp or fb['ms'] <= fp['ms']) else 0
    bb, bp = (o.get('bwd_band'), o.get('bwd_plain'))
    band_ms = (bb or {}).get('ms')
    if bp:
        env.update(bp['env'])
    if bb and bb.get('env'):
        env.update({k: v for k, v in bb['env'].items() if k != 'MS_SSD_BWD_BAND'})
    env['MS_SSD_BWD_BAND'] = 1 if band_ms is not None and (not bp or band_ms <= bp['ms']) else 0
    return {k: int(v) for k, v in env.items()}

def run_gate(script: str, env: dict, timeout=2400) -> dict:
    e = dict(os.environ)
    for k in KNOBS:
        e.pop(k, None)
    e.update({k: str(v) for k, v in env.items()})
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, '-s', os.path.join(HERE, script)], cwd=HERE, env=e, capture_output=True, text=True, timeout=timeout)
        return dict(script=script, rc=p.returncode, passed=p.returncode == 0, seconds=round(time.perf_counter() - t0, 1), stdout_tail=(p.stdout or '').strip().splitlines()[-20:], stderr_tail=(p.stderr or '').strip().splitlines()[-8:])
    except Exception as ex:
        return dict(script=script, rc=None, passed=False, seconds=round(time.perf_counter() - t0, 1), err=f'{type(ex).__name__}: {ex}'[:400])
GATES = ('gate_prod_shape.py', 'test_ms_ssd.py', 'test_ms_ssd_bwd.py')
REQUIRED_GATES = ('gate_prod_shape.py',)

def cache_dir() -> str:
    return os.environ.get('MS_SSD_TUNE_DIR') or os.path.join(HERE, 'tune_cache')

def cache_path(facts: dict, shape_class: str) -> str:
    tri = re.sub('[^0-9a-z]+', '', str(facts.get('triton', 'x')).lower())
    return os.path.join(cache_dir(), f'{facts_slug(facts)}_{shape_class}_triton{tri}.json')

def save_cache(facts: dict, shape_class: str, rec: dict) -> str:
    os.makedirs(cache_dir(), exist_ok=True)
    p = cache_path(facts, shape_class)
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, p)
    return p

def load_cached(facts: dict, shape_class: str, require_gates: bool=True):
    p = cache_path(facts, shape_class)
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            rec = json.load(f)
    except Exception:
        return None
    if rec.get('format') != CACHE_FORMAT or 'recommended_env' not in rec:
        return None
    if require_gates and (not rec.get('gates_ok', False)):
        return None
    return dict(env={k: int(v) for k, v in rec['recommended_env'].items()}, path=p, when=rec.get('when'), gates_ok=rec.get('gates_ok'), speedup=rec.get('speedup'))

def export_lines(env: dict):
    return [f'export {k}=${{{k}:-{env[k]}}}' for k in EXPORT_ORDER if k in env]

def tune(shape_class: str, facts: dict, quick=False, budget_min=40.0, gate=True, r_modes=8, log=print) -> dict:
    sweep = Sweep(budget_min * 60.0, log=log)
    out = tune_shape(shape_class, facts, sweep, r_modes, quick, log)
    rec_env = pick_env(out)
    fd, bd = (out.get('fwd_default'), out.get('bwd_default'))
    fb = out['fwd_band'] if rec_env['MS_SSD_FWD_BAND'] else out['fwd_plain']
    bb = out['bwd_band'] if rec_env['MS_SSD_BWD_BAND'] else out['bwd_plain']
    speed = {}
    if fd and fd.get('ok') and fb and fb.get('ms'):
        speed['fwd'] = round(fd['ms'] / fb['ms'], 3)
    if bd and bd.get('ok') and bb and bb.get('ms'):
        speed['bwd'] = round(bd['ms'] / bb['ms'], 3)
    log(f'[recommended {shape_class}] {fmt(rec_env)}  speedup vs code default: {speed}')
    gates = {}
    gates_ok = not gate
    if gate:
        for script in GATES:
            g = run_gate(script, rec_env)
            gates[script] = g
            log(f"[gate {script}] {('PASS' if g['passed'] else 'FAIL')} rc={g['rc']} {g['seconds']}s")
            for ln in g.get('stdout_tail', [])[-4:]:
                log(f'    {ln}')
        gates_ok = all((gates[s]['passed'] for s in REQUIRED_GATES if s in gates))
        if not gates_ok:
            log('[gate] required gate FAILED: the cache keeps the timings but marks the setting unusable (device_profile falls back to the code defaults)')
    rec = dict(format=CACHE_FORMAT, when=time.strftime('%Y-%m-%d %H:%M:%S'), facts=facts, shape_class=shape_class, shape=SHAPES[shape_class], r_modes=r_modes, quick=quick, budget_min=budget_min, protocol=dict(warmup=WARMUP, iters=ITERS, stat='median', note='fwd=MsSsdFn.apply; bwd=autograd.grad on a retained graph'), space_size=out['space_size'], best=out, runs=sweep.rows, recommended_env=rec_env, speedup=speed, gates=gates, gates_ok=gates_ok)
    p = save_cache(facts, shape_class, rec)
    log(f'[saved] {p}')
    return rec

def main():
    ap = argparse.ArgumentParser(description='Autotune the MS-SSD kernel launch knobs on the current GPU and gate them against the reference.')
    ap.add_argument('--shape-class', default='both', choices=['small', 'large', 'both'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--budget-min', type=float, default=float(os.environ.get('MS_SSD_TUNE_BUDGET', 40)))
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--r-modes', type=int, default=8)
    ap.add_argument('--show', action='store_true')
    ap.add_argument('--facts-json', default=None)
    ap.add_argument('--print-exports', default=None, metavar='CLASS')
    a = ap.parse_args()
    if a.facts_json:
        with open(a.facts_json) as f:
            facts = json.load(f)
    else:
        facts = device_facts()
    if a.print_exports:
        c = load_cached(facts, a.print_exports)
        if not c:
            print(f'# no gated cache for {facts_slug(facts)} / {a.print_exports}', file=sys.stderr)
            sys.exit(3)
        print('\n'.join(export_lines(c['env'])))
        return
    classes = ['small', 'large'] if a.shape_class == 'both' else [a.shape_class]
    if a.show:
        print(json.dumps(facts, indent=1))
        for c in classes:
            sp = config_space(facts, SHAPES[c], a.r_modes, a.quick)
            print(f'{c}: max_warps={max_warps(facts, SHAPES[c])} max_stages={max_stages(facts, SHAPES[c])} configs={space_size(sp)} ' + ' '.join((f'{k}={len(v)}' for k, v in sp.items())))
            cached = load_cached(facts, c)
            print(f"  cache: {(cached['path'] if cached else 'none')}")
        return
    print(f"[env] {facts['name']} {facts['sm']} SMs={facts['sm_count']} smem/block={facts['smem_per_block']} ({facts['smem_source']}) torch {facts['torch']} triton {facts['triton']}", flush=True)
    for c in classes:
        rec = tune(c, facts, quick=a.quick, budget_min=a.budget_min, gate=not a.no_gate, r_modes=a.r_modes, log=lambda m: print(m, flush=True))
        print('\n'.join(export_lines(rec['recommended_env'])), flush=True)
    print('AUTOTUNE DONE', flush=True)
if __name__ == '__main__':
    main()
