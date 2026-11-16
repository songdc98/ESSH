from __future__ import annotations
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_ssd_fwd import ms_ssd_reference
from ms_ssd_bwd import ms_ssd
torch.manual_seed(20260903)
DEV = 'cuda'
NAMES = ('v', 'w', 'g_r', 'dt', 'rho', 'theta', 'c_cos', 'c_sin')

def make_inputs(B, L, K, R, P, per_mode_dt):
    v = torch.randn(B, L, K, P, device=DEV)
    w = torch.rand(B, L, K, R, device=DEV)
    g_r = torch.rand(B, L, K, R, device=DEV)
    dshape = (B, L, K, R) if per_mode_dt else (B, L, K)
    dt = torch.nn.functional.softplus(torch.randn(*dshape, device=DEV) * 1.5 - 2.0)
    rho = torch.exp(-torch.nn.functional.softplus(torch.randn(K, R, device=DEV) * 1.5 - 1.0))
    theta = torch.randn(K, R, device=DEV) * 0.5
    c_cos = torch.randn(K, R, device=DEV) * 0.5
    c_sin = torch.randn(K, R, device=DEV) * 0.5
    return (v, w, g_r, dt, rho, theta, c_cos, c_sin)

def case(tag, B, L, K, R, P, C, per_mode_dt, tol=0.0001):
    args = make_inputs(B, L, K, R, P, per_mode_dt)
    proj = torch.randn(B, L, K, P, device=DEV, dtype=torch.float64)
    leaves64 = [a.double().requires_grad_(True) for a in args]
    ref64 = ms_ssd_reference(*leaves64)
    g_ref = torch.autograd.grad((ref64 * proj).sum(), leaves64)
    leaves32 = [a.clone().requires_grad_(True) for a in args]
    y = ms_ssd(*leaves32, chunk_size=C)
    fwd_rel = (y.double() - ref64).abs().max().item() / ref64.abs().max().item()
    g_got = torch.autograd.grad((y * proj.float()).sum(), leaves32)
    ok = fwd_rel <= 0.002
    print(f"[{tag} fwd] rel max err = {fwd_rel:.3e} (tol 2e-03)  {('PASS' if ok else 'FAIL')}", flush=True)
    for name, gr, gg in zip(NAMES, g_ref, g_got):
        rel = (gg.double() - gr).abs().max().item() / max(gr.abs().max().item(), 1e-30)
        good = rel <= tol
        ok &= good
        print(f"[{tag} d{name}] rel max err = {rel:.3e} (tol {tol:.0e})  {('PASS' if good else 'FAIL')}", flush=True)
    return ok

def main():
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith('MS_SSD_')}
    print(f"[env] {torch.cuda.get_device_name(0)} sm{''.join(map(str, torch.cuda.get_device_capability()))} torch {torch.__version__}  " + ' '.join((f"{k.replace('MS_SSD_', '')}={v}" for k, v in env.items())), flush=True)
    results = []
    for P, tag in ((28, 'P28-370m'), (64, 'P64-1p5b')):
        for pmdt in (True, False):
            t = f"{tag} {('per-mode-clock' if pmdt else 'shared-clock')}"
            try:
                results.append(case(t, 1, 384, 32, 8, P, 64, pmdt))
            except Exception as e:
                print(f'[{t}] FAIL {type(e).__name__}: {str(e)[:200]}', flush=True)
                results.append(False)
    if all(results):
        print(f'ALL PRODUCTION-SHAPE GATES PASSED ({len(results)} cases)', flush=True)
        return 0
    print(f'PRODUCTION-SHAPE GATES FAILED ({results.count(False)} of {len(results)})', flush=True)
    return 1
if __name__ == '__main__':
    raise SystemExit(main())
