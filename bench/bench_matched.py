from pathlib import Path
import argparse, json, sys, os, time, statistics, hashlib, traceback, importlib, socket
SPECS = {'ours_fused': dict(d_ff=5632, params=1531089696), 'm2step': dict(d_ff=3136, params=1525999872), 'm3siso': dict(d_ff=3136, params=1534915072), 'm3mimo': dict(d_ff=2816, params=1526657536), 'tfpp': dict(d_ff=4672, params=1536280576)}
TARGET = SPECS['ours_fused']['params']

def load(root):
    for p in [root / 'essh', root / 'essh' / 'ms_ssd', root / 'bench']:
        sys.path.insert(0, str(p))
    import torch
    import bench_decode_1p5b as H
    H.CFG_1P5B = dict(H.CFG_1P5B, swa_layers=[9, 19, 27])
    return (torch, H)

def build(torch, H, name, device):
    spec = SPECS[name]
    if name == 'ours_fused':
        if device == 'meta':
            with torch.device('meta'):
                m = H.V2LM(H.CFG_1P5B)
        else:
            m, _, _, _ = H.build_ours(32)
    elif name == 'tfpp':
        with torch.device(device):
            m = H.TFPP(d_ff=spec['d_ff'])
        if device != 'meta':
            m = m.to(device=device, dtype=torch.bfloat16)
    else:
        mod = importlib.import_module('mamba_ssm.modules.mamba2' if name == 'm2step' else 'mamba_ssm.modules.mamba3')
        saved = {}
        if device == 'meta' and name != 'm2step':

            def unavailable(*args, **kwargs):
                raise RuntimeError('shape-only placeholder cannot execute')
            for key in ['mamba3_mimo_combined', 'mamba3_siso_combined', 'mamba3_step_fn']:
                if getattr(mod, key, None) is None:
                    saved[key] = None
                    setattr(mod, key, unavailable)
        try:
            with torch.device(device):
                if name == 'm2step':
                    m = H.M2LM(mod.Mamba2, d_ff=spec['d_ff'], device=device)
                else:
                    m = H.M3LM(mod.Mamba3, name == 'm3mimo', d_ff=spec['d_ff'], device=device)
        finally:
            for key, value in saved.items():
                setattr(mod, key, value)
        H._cast_shell_bf16(m)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    actual = sum((p.numel() for p in m.parameters()))
    if actual != spec['params']:
        raise RuntimeError(f"{name}: expected {spec['params']}, constructed {actual}")
    if abs(actual / TARGET - 1) > 0.005:
        raise RuntimeError('parameter match exceeds 0.5%')
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', choices=list(SPECS))
    ap.add_argument('--session', type=int, choices=[1, 2, 3])
    ap.add_argument('--counts-only', action='store_true')
    a = ap.parse_args()
    torch, H = load(a.root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.counts_only:
        counts = {}
        for name in SPECS:
            m = build(torch, H, name, 'meta')
            counts[name] = dict(SPECS[name], actual_params=sum((p.numel() for p in m.parameters())), relative_gap=SPECS[name]['params'] / TARGET - 1)
            del m
        a.out.write_text(json.dumps(dict(counts=counts, common=dict(vocab=128256, width=2048, layers=28, tied_embeddings=True), essh_swa=[9, 19, 27], scope='constructor/meta parameter counts only; GPU kernel availability is not certified'), indent=2))
        return 0
    if not a.model or not a.session:
        raise RuntimeError('--model and --session required')
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA GPU is required')
    if torch.cuda.get_device_properties(0).total_memory < 75 * 2 ** 30:
        raise RuntimeError('a GPU with at least 80 GB is required (batch 512 decode)')
    r = dict(model=a.model, session=a.session, params=SPECS[a.model]['params'], spec=SPECS[a.model], rows=[], errors=[])
    r['meta'] = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda, host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'), target_params=TARGET, max_relative_gap=0.005, weights='random; shape timing, not final-checkpoint latency', cfg=H.CFG_1P5B, harness=H.__file__, harness_sha256=hashlib.sha256(Path(H.__file__).read_bytes()).hexdigest(), adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), precision='bf16 shell/linear weights; native small fp32 Mamba parameters; bf16 KV; ESSH recurrent state fp32', protocol='prefill: B1, full logits, 3 warm-ups + 5 timed synchronized wall-clock calls; decode: synthetic states/cache sized for a 2K prefix, B1/16/128/512, 50 warm-ups + 200 timed CUDA-event calls, graph and eager separately')

    def save():
        t = a.out.with_suffix('.tmp')
        t.write_text(json.dumps(r, indent=2))
        t.replace(a.out)
    torch.manual_seed(1234)
    m = build(torch, H, a.model, 'cuda')
    r['parameter_dtype_counts'] = {}
    for p in m.parameters():
        key = str(p.dtype)
        r['parameter_dtype_counts'][key] = r['parameter_dtype_counts'].get(key, 0) + p.numel()
    for blk in m.blocks:
        if hasattr(blk, 'long_chunked'):
            blk.long_chunked = True
    fwd = (lambda x: m(x, capacity=32)) if a.model == 'ours_fused' else m
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        x = torch.randint(0, 128256, (1, 64), device='cuda')
        y = fwd(x)
        if y.shape != (1, 64, 128256) or not torch.isfinite(y).all().item():
            raise RuntimeError('finite-logit smoke failed')
        del x, y
    r['meta']['finite_forward_smoke'] = True
    save()
    for L in [2048, 8192, 32768, 131072]:
        cell = dict(kind='prefill', B=1, L=L)
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, 128256, (1, L), device='cuda')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for _ in range(3):
                    fwd(x)
                torch.cuda.synchronize()
                samples = []
                for _ in range(5):
                    t = time.perf_counter()
                    fwd(x)
                    torch.cuda.synchronize()
                    samples.append(1000 * (time.perf_counter() - t))
            med = statistics.median(samples)
            cell.update(status='ok', ms=med, ktok_s=L / med, samples_ms=samples, peak_bytes=torch.cuda.max_memory_allocated(), baseline_alloc_bytes=base)
        except torch.cuda.OutOfMemoryError as e:
            cell.update(status='OOM', note=str(e))
        except Exception:
            cell.update(status='error', traceback=traceback.format_exc())
            r['errors'].append('prefill ' + str(L))
        finally:
            if 'x' in locals():
                del x
            torch.cuda.empty_cache()
        r['rows'].append(cell)
        save()
    dec = None
    if a.model == 'ours_fused':
        from decode_fused import FusedV2Decoder, drift_check
        H._randomize_spectral(m)
        dec = FusedV2Decoder(m, 32)
        r['drift'] = drift_check(dec, 1024)
        if not r['drift'].get('pass'):
            raise RuntimeError('fused phase-drift gate failed')
    H._oom_guard = lambda estimate: None
    for B in [1, 16, 128, 512]:
        try:
            tok = torch.randint(0, 128256, (B,), device='cuda')
            if a.model == 'ours_fused':
                dec.resync(2048)
                slot = torch.tensor([0], device='cuda', dtype=torch.long)
                mk = lambda: H.init_states_ours(m, B)
                step = lambda st: dec.make_step_fn(tok, st, slot, None, compiled=True)
                memory = H.ours_mem_breakdown(m, B)
            elif a.model == 'tfpp':
                mk = lambda: H.init_caches_tfpp(m, B, 2048)
                step = lambda st: lambda: H.tfpp_step(m, st, tok, 2048)
                memory = H.tfpp_mem_breakdown(m, B, 2048)
            else:
                mk = lambda: [list(blk.mixer.allocate_inference_cache(B, 1)) for blk in m.blocks]
                fn = H.m2_step if a.model == 'm2step' else H.m3_step
                step = lambda st: lambda: fn(m, st, tok)
                st = mk()
                memory = H.m3_mem_breakdown(m, st)
                del st
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                cell = H.run_cell(mk, step, memory, dict(kind='decode', B=B, L=2048), 50, 200, True)
            if cell['status'] == 'ok' and cell.get('step_ms_graph') is None:
                cell['status'] = 'error'
                r['errors'].append('graph ' + str(B))
            if cell['status'] == 'error':
                r['errors'].append('decode ' + str(B))
        except torch.cuda.OutOfMemoryError as e:
            cell = dict(kind='decode', B=B, L=2048, status='OOM', note=str(e))
        except Exception:
            cell = dict(kind='decode', B=B, L=2048, status='error', traceback=traceback.format_exc())
            r['errors'].append('decode ' + str(B))
        r['rows'].append(cell)
        save()
        torch.cuda.empty_cache()
    r['complete'] = len(r['rows']) == 8 and (not r['errors'])
    save()
    return 0 if r['complete'] else 1
if __name__ == '__main__':
    raise SystemExit(main())
