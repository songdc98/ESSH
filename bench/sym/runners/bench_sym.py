from collections import Counter
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import json
import os
import random
import sys
import tempfile
import traceback
ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT.parents[1] / 'essh', ROOT.parents[1] / 'essh/ms_ssd', ROOT.parents[1] / 'bench', ROOT / 'runners']:
    sys.path.insert(0, str(p))
import torch
import torch._inductor.config as inductor_config
inductor_config.emulate_precision_casts = True
inductor_config.force_same_precision = True
inductor_config.eager_numerics.division_rounding = True
inductor_config.eager_numerics.disable_ftz = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.enable_cudnn_sdp(False)
import bench_matched as M
torch, H = M.load(ROOT.parents[1])
from block_v2 import SWABlock
from decode_fused import FusedV2Decoder
from sym_ffn import merge_ffns
SWA = [15, 22, 27]
BATCHES = [1, 16, 128, 512]
BASELINES = ['m2step', 'm3siso', 'm3mimo', 'tfpp']
TIERS = ['T1', 'T4', 'T7']

def is_essh(label):
    return label == 'ours' or label.startswith('ours_T')

def opaque_mamba3():
    from mamba_ssm.modules import mamba3 as m3_module
    for primitive in ['apply_rotary_qk_inference_fwd', 'mamba3_step_fn']:
        original = getattr(m3_module, primitive)
        if original is None:
            raise RuntimeError(f'Missing official Mamba-3 primitive: {primitive}')
        setattr(m3_module, primitive, torch.compiler.disable(original))

def atomic_json(path, obj):
    q = path.with_suffix('.tmp')
    q.write_text(json.dumps(obj, indent=2, allow_nan=False))
    q.replace(path)

def tensors(tree):
    if torch.is_tensor(tree):
        yield tree
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from tensors(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from tensors(value)

def clone_tree(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, list):
        return [clone_tree(a) for a in x]
    if isinstance(x, tuple):
        return tuple((clone_tree(a) for a in x))
    if isinstance(x, dict):
        return {k: clone_tree(v) for k, v in x.items()}
    return x

def cast_tree(x, dtype_map):
    if torch.is_tensor(x):
        return x.to(dtype_map(x)).clone()
    if isinstance(x, list):
        return [cast_tree(a, dtype_map) for a in x]
    if isinstance(x, tuple):
        return tuple((cast_tree(a, dtype_map) for a in x))
    if isinstance(x, dict):
        return {k: cast_tree(v, dtype_map) for k, v in x.items()}
    return x

def max_rel(a, b):
    a, b = (a.float(), b.float())
    return ((a - b).abs().max() / a.abs().max().clamp_min(1e-06)).item()

def state_bytes(tree):
    return sum((t.numel() * t.element_size() for t in tensors(tree)))

class Case:

    def __init__(self, label, batch, dtype):
        name = 'ours_fused' if is_essh(label) else label.replace('_orig', '')
        self.label, self.name, self.batch = (label, name, batch)
        H.CFG_1P5B['swa_layers'] = list(SWA)
        torch.manual_seed(1234)
        if label.startswith('ours_T'):
            from kit_models import TIER_K, TIER_PARAMS, build_random_essh
            tier = label.split('_', 1)[1]
            model, _ = build_random_essh(TIER_K[tier], device='cuda')
            if TIER_PARAMS.get(tier) and sum((p.numel() for p in model.parameters())) != TIER_PARAMS[tier]:
                raise RuntimeError(f'{label}: parameter count differs from the recorded tier size')
        else:
            model = M.build(torch, H, name, 'cuda')
        if dtype == torch.float32:
            model = model.float()
        self.params = sum((p.numel() for p in model.parameters()))
        self.decoder = None
        self.merged_blocks = 0
        if name == 'ours_fused':
            if label == 'ours':
                H._randomize_spectral(model)
            self.swa_layers = [i for i, b in enumerate(model.blocks) if isinstance(b, SWABlock)]
            if self.swa_layers != SWA:
                raise RuntimeError(f'ESSH built with SWA {self.swa_layers}, expected {SWA}')
            self.decoder = FusedV2Decoder(model, model.cfg['k_max'])
            self.slot = torch.zeros(1, device='cuda', dtype=torch.long)
        else:
            self.swa_layers = []
            if not label.endswith('_orig'):
                self.merged_blocks = merge_ffns(model)
                if self.merged_blocks != len(model.blocks):
                    raise RuntimeError('not every baseline FFN was merged')
        self.model = model
        self.tok = torch.randint(0, 128256, (batch,), device='cuda')

    def fresh(self, dtype=None):
        m, B = (self.model, self.batch)
        if self.name == 'ours_fused':
            return H.init_states_ours(m, B, kv_dtype=dtype) if dtype else H.init_states_ours(m, B)
        if self.name == 'tfpp':
            return H.init_caches_tfpp(m, B, 2048, dtype=dtype or next(m.parameters()).dtype)
        return [list(b.mixer.allocate_inference_cache(B, 1)) for b in m.blocks]

    def reset(self, seed=919):
        if self.decoder is not None:
            self.decoder.resync(2048)
        torch.manual_seed(seed)
        return self.fresh()

    def native(self, states):
        if self.name == 'ours_fused':
            return self.decoder.step(self.tok, states, self.slot, None)
        if self.name == 'tfpp':
            return H.tfpp_step(self.model, states, self.tok, 2048)
        step = H.m2_step if self.name == 'm2step' else H.m3_step
        return step(self.model, states, self.tok)

    def fp32_twin(self):
        twin = copy.copy(self)
        twin.model = copy.deepcopy(self.model).float()
        twin.decoder = FusedV2Decoder(twin.model, twin.model.cfg['k_max']) if self.name == 'ours_fused' else None
        return twin

    def close(self):
        self.model = self.decoder = None

def package_versions():
    import importlib.metadata as md
    out = {}
    for name in ('torch', 'triton', 'mamba-ssm', 'causal-conv1d', 'tilelang', 'quack-kernels', 'nvidia-cutlass-dsl', 'nvidia-cutlass-dsl-libs-cu12', 'nvidia-cutlass-dsl-libs-cu13', 'apache-tvm-ffi', 'cuda-python', 'cuda-bindings', 'numpy', 'einops', 'transformers'):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out

def nvidia_driver():
    import subprocess
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader', '-i', '0'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        return f'unavailable: {exc}'

def counting_inductor():
    from torch._inductor.compile_fx import compile_fx
    box = {'graphs': 0, 'calls': 0}

    def backend(gm, example_inputs):
        box['graphs'] += 1
        compiled = compile_fx(gm, example_inputs)

        def run(*args):
            box['calls'] += 1
            return compiled(*args)
        if hasattr(compiled, '_boxed_call'):
            run._boxed_call = compiled._boxed_call
        return run
    return (backend, box)

def fp32_gate(labels, result, out, nonfatal=False):
    gate = {'fused_sequence_gate': H.run_gate_fused(), 'models': {}}
    result['fp32_gate'] = gate
    atomic_json(out, result)
    if not gate['fused_sequence_gate']['pass']:
        if not nonfatal:
            raise RuntimeError('FP32 sequence/step/fusion gate failed')
        print('[bench] WARNING: ESSH fused/stepper/chunked FP32 gate FAILED; timing continues, results flagged', flush=True)
    for label in labels:
        case = ref = None
        try:
            row = {}
            if not is_essh(label):
                ref = Case(label + '_orig', 1, torch.float32)
                case = Case(label, 1, torch.float32)
                errs = []
                for k in range(8):
                    torch.manual_seed(1700 + k)
                    t = torch.randint(0, 128256, (1,), device='cuda')
                    ref.tok.copy_(t)
                    case.tok.copy_(t)
                    s_ref = ref.reset(919 + k)
                    s_new = case.reset(919 + k)
                    a = ref.native(s_ref).float()
                    b = case.native(s_new).float()
                    errs.append({'output_max_relative': max_rel(a, b), 'state_max_relative': max((max_rel(x, y) for x, y in zip(tensors(s_ref), tensors(s_new))))})
                row['merged_vs_unmerged'] = errs
                worst = max((max(e.values()) for e in errs))
                row['merged_vs_unmerged_max'] = worst
                if worst > 0.0001:
                    raise RuntimeError(f'{label}: merged FFN differs from unmerged at FP32: {worst:g}')
                ref.close()
                ref = None
            else:
                case = Case(label, 1, torch.float32)
            compiled = torch.compile(case.native, dynamic=False, fullgraph=False)
            st = case.reset()
            for _ in range(3):
                compiled(st)
            torch.cuda.synchronize()
            del st
            cases = []
            for k in range(8):
                torch.manual_seed(1700 + k)
                case.tok.copy_(torch.randint(0, 128256, case.tok.shape, device='cuda'))
                s_ref = case.reset(919 + k)
                s_cmp = clone_tree(s_ref)
                want = case.native(s_ref).detach().float().clone()
                if case.decoder is not None:
                    case.decoder.resync(2048)
                got = compiled(s_cmp).float()
                o = max_rel(want, got)
                s = max((max_rel(x, y) for x, y in zip(tensors(s_ref), tensors(s_cmp))))
                cases.append({'output_max_relative': o, 'state_max_relative': s})
                if not torch.isfinite(got).all() or o > 0.0001 or s > 0.0001:
                    raise RuntimeError(f'{label}: FP32 compiled/native mismatch {o:g}, {s:g}')
            row['compiled_vs_native'] = cases
            row['pass'] = True
            gate['models'][label] = row
        except Exception:
            gate['models'][label] = {'pass': False, 'error': traceback.format_exc()[-3000:]}
            atomic_json(out, result)
            if not nonfatal:
                raise
            print(f'[bench] WARNING: FP32 gate FAILED for {label}; its timings will be flagged', flush=True)
        finally:
            for c in (case, ref):
                if c is not None:
                    c.close()
            case = ref = compiled = None
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        atomic_json(out, result)
    gate['pass'] = all((r.get('pass') for r in gate['models'].values())) and bool(gate['fused_sequence_gate']['pass'])
    return gate['pass']

def bf16_diagnostic(case, fp32_case):
    backend, box = counting_inductor()
    compiled = torch.compile(case.native, backend=backend, dynamic=False, fullgraph=False)
    st = case.reset()
    for _ in range(3):
        compiled(st)
    torch.cuda.synchronize()
    del st
    out = {}
    previous = torch._dynamo.config.error_on_recompile
    torch._dynamo.config.error_on_recompile = True
    try:
        for condition, std in (('zeros', 0.0), ('nonzero_0p01', 0.01), ('nonzero_0p1', 0.1), ('timing_state', None)):
            s_nat = case.reset()
            g = torch.Generator(device='cuda').manual_seed(919)
            for x in tensors(s_nat):
                if std is not None and x.is_floating_point():
                    x.zero_() if std == 0.0 else x.normal_(0.0, std, generator=g)
            s_cmp = copy.deepcopy(s_nat)
            s_fp = cast_tree(s_nat, lambda x: torch.float32 if x.is_floating_point() else x.dtype)
            fp32_case.tok.copy_(case.tok)
            if fp32_case.decoder is not None:
                fp32_case.decoder.resync(2048)
            ref32 = fp32_case.native(s_fp).float()
            if case.decoder is not None:
                case.decoder.resync(2048)
            nat = case.native(s_nat).float()
            if case.decoder is not None:
                case.decoder.resync(2048)
            calls = box['calls']
            cmp = compiled(s_cmp).float()
            torch.cuda.synchronize()
            l2 = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-08)).item()
            out[condition] = dict(compiled_vs_native_l2=l2(cmp, nat), native_vs_fp32_l2=l2(nat, ref32), compiled_vs_fp32_l2=l2(cmp, ref32), bitwise_equal=bool(torch.equal(cmp, nat)), compiled_graph_calls=box['calls'] - calls, outputs_alias=cmp.data_ptr() == nat.data_ptr(), state_compiled_vs_native_max_rel=max((max_rel(x, y) for x, y in zip(tensors(s_nat), tensors(s_cmp)))), logit_rms=nat.pow(2).mean().sqrt().item())
            if out[condition]['compiled_graph_calls'] < 1:
                raise RuntimeError('compiled step did not execute a compiled graph')
    finally:
        torch._dynamo.config.error_on_recompile = previous
    out['compiled_graphs'] = box['graphs']
    return out

def kernel_profile(call, steps=20):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            call()
        torch.cuda.synchronize()
    fd, name = tempfile.mkstemp(suffix='.json', dir=os.environ.get('TMPDIR'))
    os.close(fd)
    try:
        prof.export_chrome_trace(name)
        events = json.loads(Path(name).read_text())['traceEvents']
    finally:
        Path(name).unlink(missing_ok=True)
    kernels = Counter((e.get('name', '') for e in events if e.get('ph') == 'X' and e.get('cat') == 'kernel'))
    copies = Counter((e.get('name', '') for e in events if e.get('ph') == 'X' and e.get('cat') in ('gpu_memcpy', 'gpu_memset')))
    if not kernels:
        raise RuntimeError('profiler returned no CUDA kernels')
    return dict(steps=steps, kernels_per_step=sum(kernels.values()) / steps, memory_operations_per_step=sum(copies.values()) / steps, top_kernels=dict(kernels.most_common(12)), execution='warmed callable outside graph replay; graph replay launches the same kernels')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--device', choices=['A100', 'H200', 'B300', 'H100', '5090', '3090'], default='A100')
    ap.add_argument('--partial-device', action='store_true')
    ap.add_argument('--batches', default='1,16,128,512')
    ap.add_argument('--models', default='ours,' + ','.join(BASELINES))
    ap.add_argument('--policies', default='native,compiled')
    ap.add_argument('--orig-controls', action='store_true')
    ap.add_argument('--tiers', default='')
    ap.add_argument('--tier-batches', default='1')
    ap.add_argument('--gate', default='all')
    ap.add_argument('--no-diag', action='store_true')
    ap.add_argument('--gate-nonfatal', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    opaque_mamba3()
    dev = torch.cuda.get_device_properties(0)
    if a.device not in dev.name:
        raise RuntimeError(f'--device {a.device} but the visible GPU is {dev.name}')
    if a.device in ('H100', '5090', '3090') and (not a.partial_device):
        raise RuntimeError(f'{a.device} is a dry-run device; pass --partial-device')
    if not a.partial_device:
        need = {'A100': 75, 'H200': 130, 'B300': 250}[a.device]
        if 'MIG' in dev.name.upper() or dev.total_memory < need * 2 ** 30 or (a.device == 'A100' and dev.multi_processor_count != 108):
            raise RuntimeError(f'Formal session needs one full {a.device}, got {dev}')
    formal = [m for m in a.models.split(',') if m]
    assert set(formal) <= {'ours', *BASELINES}, formal
    flags = {'native': False, 'compiled': True}
    policies = [flags[p] for p in a.policies.split(',') if p]
    tiers = ['ours_' + t for t in a.tiers.split(',') if t]
    configs = [(l, p) for l in formal for p in policies]
    if a.orig_controls:
        configs += [(b + '_orig', True) for b in BASELINES if b in formal]
    work = [(int(b), l, p) for b in a.batches.split(',') if b for l, p in configs]
    work += [(int(b), l, p) for b in a.tier_batches.split(',') if b for l in tiers for p in policies]
    random.Random(1107 + a.session).shuffle(work)
    gate_labels = formal + tiers if a.gate == 'all' else [] if a.gate == 'none' else a.gate.split(',')
    result = dict(session=a.session, gpu=dev.name, gpu_memory_gib=dev.total_memory / 2 ** 30, sms=dev.multi_processor_count, torch=torch.__version__, cuda=torch.version.cuda, job=os.environ.get('SLURM_JOB_ID'), array_task=os.environ.get('SLURM_ARRAY_TASK_ID'), host=os.uname().nodename, context=2048, warmup=a.warmup, iters=a.iters, work_order=work, swa_layers=SWA, rows=[], errors=[], diagnostics={}, source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT / 'runners/sym_ffn.py', ROOT.parents[1] / 'bench/bench_decode_1p5b.py', ROOT.parents[1] / 'bench/bench_matched.py', ROOT.parents[1] / 'bench/decode_fused.py']}, compile_policy='torch.compile(default mode, dynamic=False, fullgraph=False) on the whole step for every model; CUDA graphs for both policies', kit=dict(version=os.environ.get('ESSH_KIT_VERSION', 'bench_sym'), device=a.device, partial_device=a.partial_device, capability=list(torch.cuda.get_device_capability(0)), uuid=str(dev.uuid), cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(), args=vars(a) | {'out': str(a.out)}, packages=package_versions(), driver=nvidia_driver()), ffn_layout='baselines: one merged gate/up GEMM (MergedFFN); *_orig controls: separate gate and up GEMMs', precision='bf16 linear weights/KV, native small fp32 Mamba parameters, ESSH fp32 state and fp64 phasor', weights='random parameter-matched shape benchmark, seed 1234')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if a.resume and a.out.exists():
        prior = json.loads(a.out.read_text())
        if prior.get('session') != a.session or prior.get('kit', {}).get('device') != a.device:
            raise RuntimeError(f'{a.out} belongs to another session/device; refusing to resume into it')
        done = {(r['batch'], r['model'], r['compile']): r for r in prior.get('rows', []) if r.get('status') in ('ok', 'OOM')}
        if prior.get('fp32_gate', {}).get('pass'):
            result['fp32_gate'] = prior['fp32_gate']
            gate_labels = [l for l in gate_labels if l not in prior['fp32_gate'].get('models', {})]
        result['diagnostics'] = prior.get('diagnostics', {})
        result['rows'] = [r for r in prior.get('rows', []) if (r['batch'], r['model'], r['compile']) in done]
        result['resumed_from_rows'] = len(result['rows'])
    atomic_json(a.out, result)
    with torch.inference_mode():
        if gate_labels:
            previous_gate = result.get('fp32_gate')
            if not fp32_gate(gate_labels, result, a.out, a.gate_nonfatal):
                if not a.gate_nonfatal:
                    raise RuntimeError('FP32 gate failed')
                result['gate_failed_labels'] = [l for l, r in result['fp32_gate']['models'].items() if not r.get('pass')]
            if previous_gate:
                result['fp32_gate']['models'] = previous_gate['models'] | result['fp32_gate']['models']
        atomic_json(a.out, result)
        for label in [] if a.no_diag else [l for l in formal if l not in result['diagnostics']]:
            case = ref = None
            try:
                case = Case(label, 1, torch.bfloat16)
                ref = case.fp32_twin()
                result['diagnostics'][label] = bf16_diagnostic(case, ref)
            except Exception:
                result['diagnostics'][label] = {'error': traceback.format_exc()[-3000:]}
            finally:
                for c in (case, ref):
                    if c is not None:
                        c.close()
                case = ref = None
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
            atomic_json(a.out, result)
        for batch, label, use_compile in work:
            if (batch, label, use_compile) in done:
                continue
            case = state = fn = call = None
            row = dict(model=label, batch=batch, compile=use_compile)
            try:
                torch.cuda.reset_peak_memory_stats()
                case = Case(label, batch, torch.bfloat16)
                row.update(params=case.params, swa_layers=case.swa_layers, merged_ffn_blocks=case.merged_blocks, weight_bytes=sum((p.numel() * p.element_size() for p in case.model.parameters())))
                state = case.reset()
                row['state_and_kv_bytes_per_sequence'] = state_bytes(state) // batch
                fn = torch.compile(case.native, dynamic=False, fullgraph=False) if use_compile else case.native
                call = lambda: fn(state)
                for _ in range(3):
                    call()
                torch.cuda.synchronize()
                row['eager'] = H.time_events(call, a.warmup, a.iters)
                row['graph'] = H.time_events_graph(call, a.warmup, a.iters)
                row['profile'] = kernel_profile(call)
                output = call()
                if output.shape != (batch, 128256) or not torch.isfinite(output).all():
                    raise RuntimeError('invalid decode output')
                row.update(status='ok', ktokens_per_second=batch / row['graph']['median_ms'], peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            except torch.OutOfMemoryError as exc:
                row.update(status='OOM', detail=str(exc)[:1500])
            except Exception:
                row.update(status='error', detail=traceback.format_exc()[-3000:])
                result['errors'].append(row)
            finally:
                if case is not None:
                    case.close()
                case = state = fn = call = output = None
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
            result['rows'].append(row)
            atomic_json(a.out, result)
            print(json.dumps({k: v for k, v in row.items() if k not in ('profile', 'detail')}), flush=True)
    finished = {(r['batch'], r['model'], r['compile']) for r in result['rows'] if r.get('status') in ('ok', 'OOM')}
    result['complete'] = finished >= set(work) and (not result['errors'])
    atomic_json(a.out, result)
    if not result['complete']:
        raise SystemExit(1)
if __name__ == '__main__':
    main()
