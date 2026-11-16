from __future__ import annotations
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_ssd_fwd import HAS_TRITON, ms_ssd_reference
from ms_ssd_bwd import ms_ssd
torch.manual_seed(823)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
NAMES = ('v', 'w', 'g_r', 'dt', 'rho', 'theta', 'c_cos', 'c_sin')

def make_inputs(B, L, K, R, P, per_mode=False):
    gshape = (B, L, K, R) if per_mode else (B, L, K)
    v = torch.randn(B, L, K, P, device=DEV)
    w = torch.rand(*gshape, device=DEV)
    g_r = torch.rand(*gshape, device=DEV)
    dt = torch.nn.functional.softplus(torch.randn(B, L, K, device=DEV) * 1.5 - 2.0)
    rho = torch.rand(K, R, device=DEV) * 0.45 + 0.5
    theta = torch.randn(K, R, device=DEV)
    c_cos = torch.randn(K, R, device=DEV) * 0.5
    c_sin = torch.randn(K, R, device=DEV) * 0.5
    return (v, w, g_r, dt, rho, theta, c_cos, c_sin)

def grad_gate(tag, B, L, K, R, P, C, tol=0.0001, per_mode=False):
    tag = f"{tag} {('per-mode' if per_mode else 'per-chan')}"
    args = make_inputs(B, L, K, R, P, per_mode=per_mode)
    proj = torch.randn(B, L, K, P, device=DEV, dtype=torch.float64)
    leaves64 = [a.double().requires_grad_(True) for a in args]
    ref64 = ms_ssd_reference(*leaves64)
    g_ref = torch.autograd.grad((ref64 * proj).sum(), leaves64)
    leaves32 = [a.clone().requires_grad_(True) for a in args]
    y = ms_ssd(*leaves32, chunk_size=C)
    g_got = torch.autograd.grad((y * proj.float()).sum(), leaves32)
    ok_all = True
    for name, gr, gg in zip(NAMES, g_ref, g_got):
        rel = (gg.double() - gr).abs().max().item() / gr.abs().max().item()
        ok = rel <= tol
        ok_all &= ok
        print(f"[{tag} d{name}] rel max err = {rel:.3e} (tol {tol:.0e})  {('PASS' if ok else 'FAIL')}", flush=True)
    return ok_all

def gb3_prefix_consistency(per_mode=False):
    B, L, K, R, P, C, Kp = (2, 256, 4, 3, 8, 64, 2)
    tag = 'per-mode' if per_mode else 'per-chan'
    args = make_inputs(B, L, K, R, P, per_mode=per_mode)
    proj = torch.randn(B, L, K, P, device=DEV)
    full = [a.clone().requires_grad_(True) for a in args]
    y = ms_ssd(*full, chunk_size=C)
    g_full = torch.autograd.grad((y * proj).sum(), full)
    sliced = [args[0][:, :, :Kp].contiguous().requires_grad_(True), args[1][:, :, :Kp].contiguous().requires_grad_(True), args[2][:, :, :Kp].contiguous().requires_grad_(True), args[3][:, :, :Kp].contiguous().requires_grad_(True)] + [a[:Kp].contiguous().requires_grad_(True) for a in args[4:]]
    ys = ms_ssd(*sliced, chunk_size=C)
    g_pre = torch.autograd.grad((ys * proj[:, :, :Kp]).sum(), sliced)
    ok_all = True
    for name, gf, gp in zip(NAMES, g_full, g_pre):
        pref = gf[:, :, :Kp] if gf.dim() >= 3 else gf[:Kp]
        err = (pref - gp).abs().max().item()
        ok = err == 0.0
        ok_all &= ok
        print(f"[GB3 prefix {tag} d{name}] max|diff| = {err:.3e}  {('PASS' if ok else 'FAIL')}", flush=True)
    if not per_mode:
        print("[GB3 note] capacity slicing happens outside the kernel; the 'masked k>=K' grads exactly zero' sub-check is n/a (skipped).", flush=True)
    return ok_all

def gb4_bf16_model_shape(per_mode=False, P=24, R=8):
    B, L, K, C = (8, 2048, 32, 64)
    tag = f"{('per-mode' if per_mode else 'per-chan')} P={P} r={R}"
    args = make_inputs(B, L, K, R, P, per_mode=per_mode)
    leaves = [a.to(torch.bfloat16).requires_grad_(True) for a in args[:4]] + [a.clone().requires_grad_(True) for a in args[4:]]
    y = ms_ssd(*leaves, chunk_size=C)
    loss = y.float().square().mean()
    loss.backward()
    ok_all = torch.isfinite(loss).item()
    print(f'[GB4 {tag} loss] {loss.item():.6e} finite={torch.isfinite(loss).item()}', flush=True)
    for name, leaf in zip(NAMES, leaves):
        g = leaf.grad
        finite = torch.isfinite(g).all().item()
        nrm = g.float().norm().item()
        ok = finite and nrm > 0.0
        ok_all &= ok
        print(f"[GB4 {tag} d{name}] finite={finite} ||grad||={nrm:.3e}  {('PASS' if ok else 'FAIL')}", flush=True)
    del leaves, y, loss
    torch.cuda.empty_cache()
    return ok_all
if __name__ == '__main__':
    if not (HAS_TRITON and DEV == 'cuda'):
        print('SKIP: backward gates need cuda+triton', flush=True)
        raise SystemExit(0)
    results = []
    for pm in (False, True):
        results += [grad_gate('GB1', 2, 256, 4, 3, 8, 64, per_mode=pm), grad_gate('GB2', 2, 128, 1, 1, 8, 32, per_mode=pm), gb3_prefix_consistency(per_mode=pm), gb4_bf16_model_shape(per_mode=pm)]
    results.append(gb4_bf16_model_shape(per_mode=True, P=48, R=16))
    if not all(results):
        print('MS-SSD BACKWARD GATES FAILED', flush=True)
        raise SystemExit(1)
    print('ALL MS-SSD BACKWARD GATES PASSED', flush=True)
