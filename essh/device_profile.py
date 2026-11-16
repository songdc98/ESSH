from __future__ import annotations
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
SITES = {'default': dict(root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), v2=os.path.dirname(os.path.abspath(__file__)), ms_ssd=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ms_ssd'), python=sys.executable, tmp_prefix='/tmp/essh', shim=None, per_job_cache=False)}

def detect_site() -> str:
    s = os.environ.get('DEVPROF_SITE')
    return s if s in SITES else 'default'
DEVICES = {'a100': dict(match='A100', cc='8.0', sm='sm80', mem_gb=80, label='NVIDIA A100-SXM4-80GB'), 'h100': dict(match='H100', cc='9.0', sm='sm90', mem_gb=80, label='NVIDIA H100 80GB HBM3'), 'rtx5090': dict(match='RTX 5090', cc='12.0', sm='sm120', mem_gb=32, label='NVIDIA GeForce RTX 5090'), 'rtx3090': dict(match='RTX 3090', cc='8.6', sm='sm86', mem_gb=24, label='NVIDIA GeForce RTX 3090'), 'auto': dict(match=None, cc=None, sm='auto', mem_gb=0, label='unrecognised GPU (autotune)')}
PARTITION_DEVICE = {}

def _nvidia_smi_rows():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,compute_cap,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    rows = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(',')]
        if len(parts) >= 4:
            rows.append(dict(index=parts[0], name=parts[1], cc=parts[2], mem_mib=parts[3]))
    return rows

def _match_device(name: str, cc: str):
    for key, d in DEVICES.items():
        if d['match'] and re.search(d['match'], name):
            return key
    for key, d in DEVICES.items():
        if cc and d['cc'] and (cc == d['cc']):
            return key
    return None

def _auto_alias(mem_gb: float) -> str:
    if mem_gb >= 70:
        return 'a100'
    if mem_gb >= 30:
        return 'rtx5090'
    return 'rtx3090'

def detect_device():
    info = dict(source=None, name=None, cc=None, mem_mib=None, warning=None)
    forced = os.environ.get('DEVPROF_DEVICE')
    if forced:
        if forced not in DEVICES:
            raise SystemExit(f'DEVPROF_DEVICE={forced!r} not in {sorted(DEVICES)}')
        info.update(source='DEVPROF_DEVICE', name=DEVICES[forced]['label'])
        return (forced, info)
    rows = _nvidia_smi_rows()
    if rows:
        pick = rows[0]
        cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        first = cvd.split(',')[0].strip() if cvd else ''
        if first.isdigit():
            for r in rows:
                if r['index'] == first:
                    pick = r
                    break
        key = _match_device(pick['name'], pick['cc'])
        info.update(source='nvidia-smi', name=pick['name'], cc=pick['cc'], mem_mib=pick['mem_mib'])
        if key and os.environ.get('DEVPROF_AUTO', '0') != '1':
            return (key, info)
        try:
            mem_gb = float(pick['mem_mib']) / 1024.0
        except (TypeError, ValueError):
            mem_gb = 0.0
        cc = pick['cc'] or ''
        info.update(auto_alias=_auto_alias(mem_gb), auto_mem_gb=round(mem_gb, 1), auto_sm='sm' + cc.replace('.', '') if cc else 'sm?', warning=f"unrecognised GPU {pick['name']!r}: kernel knobs from the autotune cache (ms_ssd/autotune.py), policies of {_auto_alias(mem_gb)}" if not key else f'DEVPROF_AUTO=1: {key} treated as auto')
        return ('auto', info)
    part = os.environ.get('SLURM_JOB_PARTITION', '')
    if part in PARTITION_DEVICE:
        key = PARTITION_DEVICE[part]
        info.update(source=f'SLURM_JOB_PARTITION={part}', name=DEVICES[key]['label'])
        return (key, info)
    info.update(source='fallback', warning='no nvidia-smi, no partition, no DEVPROF_DEVICE; using a100 knobs')
    return ('a100', info)
A100_BASE = dict(MS_SSD_FWD_BAND=1, MS_SSD_BWD_BAND=1, MS_SSD_FW_WARPS=8, MS_SSD_FW_STAGES=1, MS_SSD_BW_WARPS=16, MS_SSD_BW_STAGES=1)
RTX5090_SMALL = dict(MS_SSD_FWD_BAND=0, MS_SSD_FW_WARPS=8, MS_SSD_FW_STAGES=2, MS_SSD_BWD_BAND=1, MS_SSD_BW_WARPS=8, MS_SSD_BW_STAGES=3, MS_SSD_BWB_WARPS=8, MS_SSD_BWB_STAGES=4, MS_SSD_BWA_PAR=0, MS_SSD_BWA_WARPS=4, MS_SSD_BWA_STAGES=1)
RTX5090_LARGE = dict(RTX5090_SMALL, MS_SSD_FW_STAGES=1, MS_SSD_BW_STAGES=4)
RTX3090_SMALL = dict(MS_SSD_FWD_BAND=0, MS_SSD_FW_WARPS=4, MS_SSD_FW_STAGES=1, MS_SSD_BWD_BAND=1, MS_SSD_BW_WARPS=8, MS_SSD_BW_STAGES=3, MS_SSD_BWB_WARPS=8, MS_SSD_BWB_STAGES=2, MS_SSD_BWA_PAR=1, MS_SSD_BWA_WARPS=8, MS_SSD_BWA_STAGES=1)
CODE_DEFAULT_SMALL = dict(MS_SSD_FWD_BAND=0, MS_SSD_BWD_BAND=0)
A100_SMALL_TUNED = dict(MS_SSD_FWD_BAND=0, MS_SSD_FW_WARPS=8, MS_SSD_FW_STAGES=2, MS_SSD_BWD_BAND=1, MS_SSD_BW_WARPS=8, MS_SSD_BW_STAGES=2, MS_SSD_BWB_WARPS=8, MS_SSD_BWB_STAGES=3, MS_SSD_BWA_PAR=0, MS_SSD_BWA_WARPS=4, MS_SSD_BWA_STAGES=1)
KERNEL = {'a100': {'small': dict(A100_SMALL_TUNED), 'large': dict(A100_BASE)}, 'h100': {'small': dict(A100_SMALL_TUNED), 'large': dict(A100_SMALL_TUNED)}, 'rtx5090': {'small': dict(RTX5090_SMALL), 'large': dict(RTX5090_LARGE)}, 'rtx3090': {'small': dict(RTX3090_SMALL), 'large': dict(RTX3090_SMALL)}}
SOURCES = {'a100': 'A100: large shape (P=64) grid optimum; small shape (P=28) tuned band backward; forward and gradient gates pass', 'h100': 'H100: tuned small-shape knobs for both shape classes; forward and gradient gates pass on sm90', 'rtx5090': 'RTX 5090: plain forward, band backward; forward and gradient gates pass', 'rtx3090': 'RTX 3090: plain forward, band backward (off for r > 8); forward and gradient gates pass'}
KNOB_ORDER = ('MS_SSD_FWD_BAND', 'MS_SSD_BWD_BAND', 'MS_SSD_FW_WARPS', 'MS_SSD_FW_STAGES', 'MS_SSD_FWB_WARPS', 'MS_SSD_FWB_STAGES', 'MS_SSD_BW_WARPS', 'MS_SSD_BW_STAGES', 'MS_SSD_BWB_WARPS', 'MS_SSD_BWB_STAGES', 'MS_SSD_BWA_PAR', 'MS_SSD_BWA_WARPS', 'MS_SSD_BWA_STAGES', 'MS_SSD_BWI_WARPS', 'MS_SSD_BWF_WARPS')

def _autotune_module():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.environ.get('MS_SSD_DIR'), os.path.join(here, 'ms_ssd'), os.path.join(os.path.dirname(here), 'ms_ssd')):
        if d and os.path.isfile(os.path.join(d, 'autotune.py')):
            if d not in sys.path:
                sys.path.insert(0, d)
            import importlib
            return importlib.import_module('autotune')
    return None

def _auto_kernel_env(shape_class: str, dinfo: dict):
    at = _autotune_module()
    if at is None:
        return ({}, ['auto: ms_ssd/autotune.py not found; code defaults'])
    try:
        facts = at.device_facts()
    except Exception as e:
        return ({}, [f'auto: device facts unavailable ({type(e).__name__}); code defaults'])
    c = at.load_cached(facts, shape_class)
    if c:
        return (dict(c['env']), [f"auto: knobs from {c['path']} (gated, {c['when']}, speedup {c.get('speedup')})"])
    return ({}, [f'auto: no gated cache for {at.facts_slug(facts)}/{shape_class}; code defaults. Tune once with: python ms_ssd/autotune.py --shape-class {shape_class}'])

def kernel_env(device: str, shape_class: str, r_modes: int=8, dinfo: dict=None) -> dict:
    if device == 'auto':
        env, notes = _auto_kernel_env(shape_class, dinfo or {})
        if r_modes > 8 and int(env.get('MS_SSD_BWD_BAND', 0)) == 1:
            env['MS_SSD_BWD_BAND'] = 0
            notes.append('r_modes>8: band backward forced off (validated for r<=8 only)')
        return (env, notes)
    env = dict(KERNEL[device][shape_class])
    notes = []
    if r_modes > 8 and int(env.get('MS_SSD_BWD_BAND', 0)) == 1:
        env['MS_SSD_BWD_BAND'] = 0
        notes.append('r_modes>8: band backward forced off (validated for r<=8 only)')
    if device == 'rtx3090' and r_modes > 8:
        env['MS_SSD_BWD_BAND'] = 0
        notes.append('rtx3090 r_modes>8: band backward forced off (validated for r<=8 only)')
    return (env, notes)

def _argval(argv, flag, default=None, cast=int):
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            try:
                return cast(argv[i + 1])
            except ValueError:
                return default
        if a.startswith(flag + '='):
            try:
                return cast(a.split('=', 1)[1])
            except ValueError:
                return default
    return default

def shape_class(argv) -> dict:
    forced = os.environ.get('DEVPROF_SHAPE')
    d_model = _argval(argv, '--d-model')
    k_max = _argval(argv, '--k-max', 32)
    head_dim = _argval(argv, '--head-dim')
    r_modes = _argval(argv, '--r-modes', 8)
    P = None
    if head_dim:
        P = head_dim
    elif d_model:
        P = d_model // max(1, k_max)
    if forced in ('small', 'large'):
        cls, src = (forced, 'DEVPROF_SHAPE')
    elif P is not None:
        cls, src = ('small' if P <= 32 else 'large', 'args')
    else:
        cls, src = ('small', 'default (no --d-model in args)')
    return dict(P=P, k_max=k_max, r_modes=r_modes, cls=cls, source=src)
MICRO_BATCH = {'a100': 8, 'h100': 8, 'rtx5090': 4, 'rtx3090': 1}
MICRO_BATCH_LEGACY = {'rtx5090': 2, 'rtx3090': 1}
ACT_CHECKPOINT = {'rtx5090': dict(n=1, min_batch=8, verified=True, note='micro-batch 4 fits without activation checkpointing; from micro-batch 8 the profile appends --act-checkpoint 1 (memory safety net, same numerics)'), 'rtx3090': dict(n=1, min_batch=2, verified=False, note='micro-batch 1 without checkpointing; from micro-batch 2 the profile appends --act-checkpoint 1 (not timed on this device)')}
MICRO_BATCH_MB32 = {}

def act_checkpoint_policy(device: str, argv, role: str='train') -> dict:
    pol = ACT_CHECKPOINT.get(device)
    out = dict(n=0, min_batch=0, applied=False, extra_args='', reason='')
    if pol is None:
        out['reason'] = f'no checkpoint policy for {device} (stays off)'
        return out
    out.update(n=pol['n'], min_batch=pol['min_batch'])
    if role != 'train':
        out['reason'] = f'role {role}: policy applies to training launches only'
        return out
    explicit = _argval(argv, '--act-checkpoint')
    if explicit is not None or any((x.startswith('--act-checkpoint') for x in argv)):
        out['reason'] = f"--act-checkpoint given explicitly in the arm's flags ({explicit})"
        return out
    bs = _argval(argv, '--batch-size')
    if bs is None:
        out['reason'] = 'no --batch-size in args (trainer default 8 would apply): not added'
        return out
    if bs < pol['min_batch']:
        out['reason'] = f"--batch-size {bs} < {pol['min_batch']}: legacy realization fits without checkpointing, nothing added"
        return out
    out.update(applied=True, extra_args=f"--act-checkpoint {pol['n']}", reason=f"--batch-size {bs} >= {pol['min_batch']} on {device}")
    return out

def train_realization(device: str, world: int, seq_per_step: int, f: float=0.75, variant: str='default') -> dict:
    if variant == 'mb32':
        if device not in MICRO_BATCH_MB32:
            raise SystemExit(f'variant mb32 has no realization on {device}')
        B = MICRO_BATCH_MB32[device]
    else:
        B = MICRO_BATCH[device]
    if seq_per_step % (B * world):
        raise SystemExit(f'{seq_per_step} sequences/step not divisible by B={B} x world={world} on {device}')
    accum = seq_per_step // B
    per_rank = accum // world
    full = int(round(f * per_rank))
    out = dict(batch_size=B, grad_accum=accum, full_microbatches=full, per_rank_microbatches=per_rank, full_share=full / per_rank if per_rank else None, variant=variant, rank_mix_period=0, verified=True, note='')
    pol = ACT_CHECKPOINT.get(device)
    if pol is not None and variant == 'default' and (B >= pol['min_batch']):
        out.update(act_checkpoint=pol['n'], verified=bool(pol['verified']), note='needs --act-checkpoint %d (profile appends it); %s' % (pol['n'], pol['note']))
    if per_rank == 1:
        p = int(round(1.0 / (1.0 - f)))
        out.update(full_microbatches=0, rank_mix_period=p, full_share=1.0 - 1.0 / p, note=f'per-rank single micro-batch: use --rank-mix-period {p} (world {world}: {world - world // p} full ranks per step)')
    elif full >= per_rank:
        out.update(verified=False, note='full >= per-rank micro-batches: the trainer guard would abort')
    if variant == 'mb32' and seq_per_step > 128:
        out.update(verified=False, note=(out['note'] + '; B=32 at the 1.5B shape is not memory-verified on 180 GB').strip('; '))
    return out

def rescale_full(argv, world: int, world_ref: int=4):
    out = list(argv)
    accum = _argval(argv, '--grad-accum', 16)
    for i, a in enumerate(out):
        if a == '--full-microbatches' and i + 1 < len(out):
            n = int(out[i + 1])
            if not n:
                continue
            per_ref, per_here = (accum // world_ref, accum // world)
            scaled = n * world_ref // world if n * world_ref % world == 0 else None
            if n < per_ref and scaled is not None and (scaled < per_here):
                out[i + 1] = str(scaled)
            elif n < per_here:
                out[i + 1] = str(n)
            else:
                raise SystemExit(f'--full-microbatches {n} is not valid for --grad-accum {accum} on {world} rank(s)')
    return out
EVAL = {'a100': dict(ft_ok=1, ft_batch=4, ft_accum=16, niah_batch=8, lmeval_batch=16, ft_wall='n/a', tail_wall='n/a'), 'h100': dict(ft_ok=1, ft_batch=4, ft_accum=16, niah_batch=8, lmeval_batch=16, ft_wall='n/a', tail_wall='n/a'), 'rtx5090': dict(ft_ok=0, ft_batch=4, ft_accum=16, ft_act_checkpoint=1, niah_batch=4, lmeval_batch=16, ft_wall='n/a', tail_wall='n/a'), 'rtx3090': dict(ft_ok=0, ft_batch=1, ft_accum=64, ft_act_checkpoint=1, niah_batch=4, lmeval_batch=16, ft_wall='n/a', tail_wall='n/a')}

def eval_policy(device: str) -> dict:
    return dict(EVAL[device])

def sdpa_shim(device: str, site: str, sm: str=None):
    sm = sm or DEVICES[device]['sm']
    if sm in ('sm90', 'sm100'):
        return SITES.get(site, {}).get('shim')
    return None

def cache_dirs(site: str, tag: str) -> dict:
    s = SITES.get(site, SITES['default'])
    pre = s['tmp_prefix']
    if s['per_job_cache']:
        jid = os.environ.get('SLURM_JOB_ID') or f'pid{os.getpid()}'
        return dict(inductor=f'{pre}_ind_{tag}_{jid}', triton=f'{pre}_trt_{tag}_{jid}', cleanup=1)
    return dict(inductor=f'{pre}_inductor_{tag}', triton=f'{pre}_triton_essh_{tag}', cleanup=0)

def resolve(argv, world=None, seq_per_step=None, role='train', tag='job', variant=None):
    site = detect_site()
    device, dinfo = detect_device()
    sc = shape_class(argv)
    kenv, notes = kernel_env(device, sc['cls'], sc['r_modes'], dinfo)
    pol = dinfo.get('auto_alias', device) if device == 'auto' else device
    if device == 'auto':
        notes.append(dinfo.get('warning') or 'auto device')
    cand = os.environ.get('DEVPROF_KNOBS_JSON')
    if cand:
        kenv = {k: int(v) for k, v in json.loads(cand).items()}
        notes.append('knobs taken from DEVPROF_KNOBS_JSON (candidate under test)')
    variant = variant or os.environ.get('DEVPROF_VARIANT', 'default')
    sm = dinfo.get('auto_sm', 'sm?') if device == 'auto' else DEVICES[device]['sm']
    mem_gb = dinfo.get('auto_mem_gb', 0) if device == 'auto' else DEVICES[device]['mem_gb']
    prof = dict(site=site, device=device, policy_device=pol, device_info=dinfo, sm=sm, mem_gb=mem_gb, shape=sc, kernel_env=kenv, notes=notes, role=role, sdpa_shim=sdpa_shim(device, site, sm), cache=cache_dirs(site, tag), eval=eval_policy(pol), source=SOURCES[device] if device != 'auto' else f'autotune cache (policies of {pol})')
    prof['act_checkpoint'] = act_checkpoint_policy(pol, argv, role)
    if prof['act_checkpoint']['applied']:
        notes.append('act-checkpoint: ' + prof['act_checkpoint']['reason'] + ' -> DEVPROF_EXTRA_ARGS=' + prof['act_checkpoint']['extra_args'])
    if world:
        seq = seq_per_step or 128
        try:
            prof['train'] = train_realization(pol, world, seq, 0.75, variant)
            _bs = _argval(argv, '--batch-size')
            if _bs is not None and _bs != prof['train']['batch_size']:
                notes.append(f"args --batch-size {_bs} differs from the profile realization {prof['train']['batch_size']} x {prof['train']['grad_accum']} / {prof['train']['full_microbatches']} full (profile is advisory; legacy numbers still run)")
        except SystemExit as e:
            prof['train'] = dict(batch_size=0, grad_accum=0, full_microbatches=0, rank_mix_period=0, verified=False, note=str(e))
            notes.append(f'no reference realization: {e}')
        prof['world'] = world
        prof['seq_per_step'] = seq
    overridden = {k: os.environ[k] for k in kenv if k in os.environ and os.environ[k] != str(kenv[k])}
    prof['env_overrides'] = overridden
    return prof

def profile_name(prof):
    return f"{prof['device']}-{prof['shape']['cls']}"

def shell_lines(prof):
    lines = []
    for k in KNOB_ORDER:
        if k in prof['kernel_env']:
            lines.append(f"export {k}=${{{k}:-{prof['kernel_env'][k]}}}")
    lines.append(f'export DEVICE_PROFILE={shlex.quote(profile_name(prof))}')
    lines.append(f"export DEVPROF_DEVICE_KEY={prof['device']}")
    lines.append(f"export DEVPROF_POLICY_DEVICE={prof.get('policy_device', prof['device'])}")
    lines.append(f"export DEVPROF_SM={prof['sm']}")
    lines.append(f"export DEVPROF_SITE={prof['site']}")
    lines.append(f"export DEVPROF_SHAPE_CLASS={prof['shape']['cls']}")
    lines.append(f"export DEVPROF_P={prof['shape']['P'] or 0}")
    lines.append(f"export DEVPROF_SDPA_SHIM={shlex.quote(prof['sdpa_shim'] or '')}")
    c = prof['cache']
    lines.append(f"export DEVPROF_INDUCTOR_CACHE={shlex.quote(c['inductor'])}")
    lines.append(f"export DEVPROF_TRITON_CACHE={shlex.quote(c['triton'])}")
    lines.append(f"export DEVPROF_CACHE_CLEANUP={c['cleanup']}")
    e = prof['eval']
    for k in ('ft_ok', 'ft_batch', 'ft_accum', 'niah_batch', 'lmeval_batch'):
        lines.append(f'export DEVPROF_{k.upper()}={e[k]}')
    ac = prof['act_checkpoint']
    lines.append(f"export DEVPROF_ACT_CHECKPOINT={(ac['n'] if ac['applied'] else 0)}")
    lines.append(f"export DEVPROF_EXTRA_ARGS={shlex.quote(ac['extra_args'])}")
    ft_ck = int(e.get('ft_act_checkpoint', 0))
    lines.append(f'export DEVPROF_FT_ACT_CHECKPOINT={ft_ck}')
    lines.append('export DEVPROF_FT_EXTRA_ARGS=' + shlex.quote(f'--act-checkpoint {ft_ck}' if ft_ck else ''))
    if 'train' in prof:
        t = prof['train']
        lines.append(f"export DEVPROF_TRAIN_BATCH={t['batch_size']}")
        lines.append(f"export DEVPROF_TRAIN_ACCUM={t['grad_accum']}")
        lines.append(f"export DEVPROF_TRAIN_FULL={t['full_microbatches']}")
        lines.append(f"export DEVPROF_RANK_MIX_PERIOD={t['rank_mix_period']}")
        lines.append(f"export DEVPROF_TRAIN_VERIFIED={(1 if t['verified'] else 0)}")
    knobs = ' '.join((f"{k.replace('MS_SSD_', '')}={prof['kernel_env'][k]}" for k in KNOB_ORDER if k in prof['kernel_env']))
    summ = f"[device_profile] {profile_name(prof)} ({prof['device_info'].get('name')}, {prof['sm']}, via {prof['device_info'].get('source')}) P={prof['shape']['P']} [{prof['shape']['source']}] knobs: {knobs}{(' shim=' + prof['sdpa_shim'] if prof['sdpa_shim'] else '')}"
    if prof['notes']:
        summ += ' | ' + '; '.join(prof['notes'])
    if prof['env_overrides']:
        summ += ' | env overrides kept: ' + ' '.join((f'{k}={v}' for k, v in prof['env_overrides'].items()))
    if prof['device_info'].get('warning'):
        summ += ' | WARNING: ' + prof['device_info']['warning']
    lines.append(f'export DEVPROF_SUMMARY={shlex.quote(summ)}')
    return lines

def table_md():
    rows = ['| device | sm | mem | class | knobs | source |', '|---|---|---|---|---|---|']
    for dev in KERNEL:
        for cls in ('small', 'large'):
            env, _ = kernel_env(dev, cls)
            knobs = ' '.join((f"{k.replace('MS_SSD_', '')}={env[k]}" for k in KNOB_ORDER if k in env))
            rows.append(f"| {dev} | {DEVICES[dev]['sm']} | {DEVICES[dev]['mem_gb']} GB | {cls} | `{knobs}` | {SOURCES[dev]} |")
    return '\n'.join(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['shell', 'show', 'rescale-full', 'table'])
    ap.add_argument('--world', type=int, default=0)
    ap.add_argument('--world-ref', type=int, default=4)
    ap.add_argument('--seq-per-step', type=int, default=0)
    ap.add_argument('--role', default='train')
    ap.add_argument('--tag', default='job')
    ap.add_argument('--variant', default=None)
    argv = sys.argv[1:]
    if '--' in argv:
        i = argv.index('--')
        opts, rest = (argv[:i], argv[i + 1:])
    else:
        opts, rest = (argv, [])
    a = ap.parse_args(opts)
    if a.cmd == 'table':
        print(table_md())
        return
    if a.cmd == 'rescale-full':
        print(' '.join((shlex.quote(x) for x in rescale_full(rest, a.world, a.world_ref))))
        return
    prof = resolve(rest, world=a.world or None, seq_per_step=a.seq_per_step or None, role=a.role, tag=a.tag, variant=a.variant)
    if a.cmd == 'show':
        print(json.dumps(prof, indent=1))
    else:
        print('\n'.join(shell_lines(prof)))
if __name__ == '__main__':
    main()
