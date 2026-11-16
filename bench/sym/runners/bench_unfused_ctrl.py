import argparse
import gc
import json
import random
import sys
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sym as S
torch, H = (S.torch, S.H)
T_POS = 2048

class Impl:

    def __init__(self, impl, batch, dtype):
        self.case = S.Case('ours', batch, dtype)
        self.impl, self.batch = (impl, batch)
        self.model = self.case.model
        self.K = self.model.cfg['k_max']

    def reset(self):
        return self.case.reset()

    def native(self, states):
        if self.impl == 'fused':
            return self.case.native(states)
        return H.step_ours(self.model, states, self.case.tok, self.K, T_POS)

def rel(a, b):
    a, b = (a.float(), b.float())
    return ((a - b).abs().max() / a.abs().max().clamp_min(1e-06)).item()

def numerics(result):
    out = {}
    fused = Impl('fused', 1, torch.float32)
    unf = Impl.__new__(Impl)
    unf.case, unf.impl, unf.batch, unf.model, unf.K = (fused.case, 'unfused', 1, fused.model, fused.K)
    st_f = fused.reset()
    st_u = S.clone_tree(st_f)
    st_c = S.clone_tree(st_f)
    with torch.inference_mode():
        y_f = fused.native(st_f)
        y_u = unf.native(st_u)
        y_c = torch.compile(unf.native, dynamic=False, fullgraph=False)(st_c)
    out['unfused_vs_fused_rel'] = rel(y_f, y_u)
    out['unfused_compiled_vs_native_rel'] = rel(y_u, y_c)
    out['pass'] = bool(out['unfused_vs_fused_rel'] <= 0.002 and out['unfused_compiled_vs_native_rel'] <= 0.0001)
    result['numerics_fp32_B1'] = out
    del fused, unf, st_f, st_u, st_c
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return out['pass']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', choices=['A100', 'H200', 'B300', 'H100', '5090', '3090'], default='A100')
    ap.add_argument('--partial-device', action='store_true')
    ap.add_argument('--batches', default='1,16,128,512')
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    a = ap.parse_args()
    S.opaque_mamba3()
    dev = torch.cuda.get_device_properties(0)
    if a.device not in dev.name:
        raise RuntimeError(f'--device {a.device} but the visible GPU is {dev.name}')
    if a.device in ('H100', '5090', '3090') and (not a.partial_device):
        raise RuntimeError(f'{a.device} is a dry-run device; pass --partial-device')
    if not a.partial_device:
        need = {'A100': 75, 'H200': 130, 'B300': 250}[a.device]
        if 'MIG' in dev.name.upper() or dev.total_memory < need * 2 ** 30 or (a.device == 'A100' and dev.multi_processor_count != 108):
            raise RuntimeError(f'Formal session needs one full {a.device}, got {dev}')
    result = dict(session=a.session, gpu=dev.name, torch=torch.__version__, cuda=torch.version.cuda, kit=dict(device=a.device, partial_device=a.partial_device, args=vars(a) | {'out': str(a.out)}, packages=S.package_versions(), driver=S.nvidia_driver(), uuid=str(dev.uuid), cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled()), protocol='fused vs unfused ESSH 1.531B, compiled (whole step) and native, CUDA graph and eager, t=2048', rows=[])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        prior = json.loads(a.out.read_text())
        if prior.get('session') != a.session or prior.get('kit', {}).get('device') != a.device:
            raise RuntimeError(f'{a.out} belongs to another session/device')
        result['rows'] = [r for r in prior.get('rows', []) if r.get('status') in ('ok', 'OOM')]
        result['numerics_fp32_B1'] = prior.get('numerics_fp32_B1')
        done = {(r['impl'], r['batch'], r['compile']) for r in result['rows']}
    S.atomic_json(a.out, result)
    if a.session == 1 and (not result.get('numerics_fp32_B1')):
        try:
            ok = numerics(result)
            print(f"[ctrl] FP32 numerics {('PASS' if ok else 'FAIL')}: {result['numerics_fp32_B1']}", flush=True)
        except Exception:
            result['numerics_fp32_B1'] = {'pass': False, 'error': traceback.format_exc()[-3000:]}
            print('[ctrl] FP32 numerics crashed (recorded; timing continues)', flush=True)
        S.atomic_json(a.out, result)
    work = [(impl, int(b), c) for impl in ('fused', 'unfused') for b in a.batches.split(',') if b for c in (True, False)]
    random.Random(1111 + a.session).shuffle(work)
    with torch.inference_mode():
        for impl, batch, use_compile in work:
            if (impl, batch, use_compile) in done:
                continue
            obj = state = fn = call = None
            row = dict(impl=impl, model=f'essh_{impl}', batch=batch, compile=use_compile)
            try:
                torch.cuda.reset_peak_memory_stats()
                obj = Impl(impl, batch, torch.bfloat16)
                row.update(params=obj.case.params, swa_layers=obj.case.swa_layers)
                state = obj.reset()
                row['state_and_kv_bytes_per_sequence'] = S.state_bytes(state) // batch
                fn = torch.compile(obj.native, dynamic=False, fullgraph=False) if use_compile else obj.native
                call = lambda: fn(state)
                for _ in range(3):
                    call()
                torch.cuda.synchronize()
                row['eager'] = H.time_events(call, a.warmup, a.iters)
                row['graph'] = H.time_events_graph(call, a.warmup, a.iters)
                row['profile'] = S.kernel_profile(call)
                output = call()
                if output.shape != (batch, 128256) or not torch.isfinite(output).all():
                    raise RuntimeError('invalid decode output')
                row.update(status='ok', peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            except torch.OutOfMemoryError as exc:
                row.update(status='OOM', detail=str(exc)[:1500])
            except Exception:
                row.update(status='error', detail=traceback.format_exc()[-3000:])
            finally:
                obj = state = fn = call = None
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
            result['rows'].append(row)
            S.atomic_json(a.out, result)
            g = row.get('graph', {}).get('median_ms')
            print(f"[ctrl] s{a.session} {impl:8s} B={batch:<4d} {('compiled' if use_compile else 'native  ')} {row['status']} graph {(g if g is None else round(g, 3))} ms", flush=True)
    bad = [r for r in result['rows'] if r['status'] not in ('ok', 'OOM')]
    print(f"[ctrl] session {a.session}: {len(result['rows'])} cells, {len(bad)} errors -> {a.out}", flush=True)
    raise SystemExit(1 if bad else 0)
if __name__ == '__main__':
    main()
