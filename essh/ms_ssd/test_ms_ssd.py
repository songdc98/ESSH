from __future__ import annotations
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_ssd_fwd import HAS_TRITON, ms_ssd_forward, ms_ssd_reference, ms_ssd_torch_chunked
torch.manual_seed(197)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TOL = 0.002
B, L, K, R, P, C = (2, 256, 4, 3, 8, 64)

def make_inputs(dt_mode, device=DEV, per_mode=False, shape=None):
    B, L, K, R, P = shape if shape else (globals()['B'], globals()['L'], globals()['K'], globals()['R'], globals()['P'])
    gshape = (B, L, K, R) if per_mode else (B, L, K)
    v = torch.randn(B, L, K, P, device=device)
    w = torch.rand(*gshape, device=device)
    g_r = torch.rand(*gshape, device=device)
    if dt_mode == 'const':
        dt = torch.full((B, L, K), 0.05, device=device)
    else:
        dt = torch.nn.functional.softplus(torch.randn(B, L, K, device=device) * 1.5 - 2.0)
    rho = torch.rand(K, R, device=device) * 0.45 + 0.5
    theta = torch.randn(K, R, device=device)
    c_cos = torch.randn(K, R, device=device) * 0.5
    c_sin = torch.randn(K, R, device=device) * 0.5
    return (v, w, g_r, dt, rho, theta, c_cos, c_sin)

def rel_err(got, ref):
    return (got.double() - ref).abs().max().item() / ref.abs().max().item()

def g1_triton_vs_reference():
    if not (HAS_TRITON and DEV == 'cuda'):
        print('[G1 triton-vs-ref] SKIP (no cuda/triton)')
        return None
    ok_all = True
    for pm in (False, True):
        tag = 'per-mode' if pm else 'per-chan'
        for dt_mode in ('const', 'random'):
            args = make_inputs(dt_mode, per_mode=pm)
            ref = ms_ssd_reference(*args)
            for dtype in (torch.float32, torch.bfloat16):
                v, w, g_r, dt = (a.to(dtype) for a in args[:4])
                got = ms_ssd_forward(v, w, g_r, dt, *args[4:], chunk=C)
                rel = rel_err(got, ref)
                tol = TOL if dtype == torch.float32 else 0.02
                ok = rel <= tol
                ok_all &= ok
                print(f"[G1 triton-vs-ref {tag} {dt_mode} {str(dtype)[6:]}] rel max err = {rel:.3e} (tol {tol:.0e})  {('PASS' if ok else 'FAIL')}", flush=True)
    return ok_all

def g2_chunked_vs_reference():
    ok_all = True
    for pm in (False, True):
        tag = 'per-mode' if pm else 'per-chan'
        for dt_mode in ('const', 'random'):
            args = make_inputs(dt_mode, per_mode=pm)
            ref = ms_ssd_reference(*args)
            got = ms_ssd_torch_chunked(*args, chunk=C)
            rel = rel_err(got, ref)
            ok = rel <= TOL
            ok_all &= ok
            print(f"[G2 chunked-vs-ref {tag} {dt_mode}] rel max err = {rel:.3e} (tol {TOL:.0e})  {('PASS' if ok else 'FAIL')}", flush=True)
    return ok_all

def g3_prefix_consistency():
    Kp = 2
    ok_all = True
    for pm in (False, True):
        tag = 'per-mode' if pm else 'per-chan'
        args = list(make_inputs('random', per_mode=pm))
        fns = [('torch_chunked', lambda a: ms_ssd_torch_chunked(*a, chunk=C))]
        if HAS_TRITON and DEV == 'cuda':
            fns.append(('triton', lambda a: ms_ssd_forward(*a, chunk=C)))
        for name, fn in fns:
            before = fn(args)[..., :Kp, :].float().clone()
            tail = list(args)
            for i in (4, 5, 6, 7):
                p = tail[i].clone()
                p[Kp:] = torch.rand_like(p[Kp:]) * 0.8 + 0.1
                tail[i] = p
            after = fn(tail)[..., :Kp, :].float()
            err = (before - after).abs().max().item()
            ok = err == 0.0
            ok_all &= ok
            print(f"[G3 prefix-consistency {tag} {name}] max|diff| = {err:.3e}  {('PASS' if ok else 'FAIL')}", flush=True)
    return ok_all

def g4_capacity_shapes():
    if not (HAS_TRITON and DEV == 'cuda'):
        print('[G4 shapes] SKIP (no cuda/triton)')
        return None
    ok_all = True
    for Pv in (24, 48, 72):
        for Rv in (8, 16):
            for pm in (False, True):
                shape = (1, 128, 2, Rv, Pv)
                args = make_inputs('random', per_mode=pm, shape=shape)
                ref = ms_ssd_reference(*args)
                got = ms_ssd_forward(*args, chunk=C)
                rel = rel_err(got, ref)
                ok = rel <= TOL
                ok_all &= ok
                tag = 'per-mode' if pm else 'per-chan'
                print(f"[G4 shapes P={Pv} r={Rv} {tag}] rel max err = {rel:.3e}  {('PASS' if ok else 'FAIL')}", flush=True)
    return ok_all
if __name__ == '__main__':
    results = [g1_triton_vs_reference(), g2_chunked_vs_reference(), g3_prefix_consistency(), g4_capacity_shapes()]
    hard = [r for r in results if r is not None]
    if not all(hard):
        print('MS-SSD GATES FAILED', flush=True)
        raise SystemExit(1)
    skipped = sum((r is None for r in results))
    print(f'ALL MS-SSD GATES PASSED ({len(hard)} run, {skipped} skipped)', flush=True)
