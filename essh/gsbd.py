from __future__ import annotations
import os
import torch

def channel_perm_indices(mixer, perm: torch.Tensor) -> torch.Tensor:
    P = mixer.P
    return (perm.view(-1, 1) * P + torch.arange(P, device=perm.device)).reshape(-1)

def permute_layer_channels(mixer, perm, opt=None) -> None:
    device = mixer.in_proj.weight.device
    perm = perm.to(device)
    K, P, r = (mixer.k_max, mixer.P, mixer.r)
    v_idx = channel_perm_indices(mixer, perm)
    m_idx = (perm.view(-1, 1) * r + torch.arange(r, device=device)).reshape(-1)

    def apply(param, index, dim):
        with torch.no_grad():
            param.data.copy_(param.data.index_select(dim, index))
            if opt is not None and param in opt.state:
                for key in ('exp_avg', 'exp_avg_sq'):
                    buf = opt.state[param].get(key)
                    if buf is not None:
                        buf.copy_(buf.index_select(dim, index))
    if mixer.use_zgate:
        full = torch.cat([v_idx, K * P + v_idx])
    else:
        full = v_idx
    apply(mixer.in_proj.weight, full, 0)
    if mixer.use_conv:
        apply(mixer.conv1d.weight, v_idx, 0)
        apply(mixer.conv1d.bias, v_idx, 0)
    gate_idx = m_idx if getattr(mixer, 'per_mode_gates', False) else perm
    for t in (mixer.write_gate.weight, mixer.write_gate.bias, mixer.read_gate.weight, mixer.read_gate.bias):
        apply(t, gate_idx, 0)
    clock_idx = m_idx if getattr(mixer, 'per_mode_clock', False) else perm
    for t in (mixer.dt_proj.weight, mixer.dt_bias):
        apply(t, clock_idx, 0)
    for t in (mixer.rho_raw, mixer.theta, mixer.c_cos, mixer.c_sin):
        apply(t, perm, 0)
    if getattr(mixer, 'trap_lam', None) is not None:
        apply(mixer.trap_lam, perm, 0)
    if getattr(mixer, 'lam_gate', None) is not None:
        apply(mixer.lam_gate.weight, gate_idx, 0)
        apply(mixer.lam_gate.bias, gate_idx, 0)
    for name in ('v_norm_g', 'v_blend_g'):
        t = getattr(mixer, name, None)
        if t is not None:
            apply(t, perm, 0)
    apply(mixer.out_proj.weight, v_idx, 1)

@torch.inference_mode()
@torch.no_grad()
def probe_energies(model, probe_batches, device) -> torch.Tensor:
    for blk in model.blocks:
        blk.mixer.capture_channel_energy = True
        blk.mixer.channel_energy = None
    acc = None
    for x in probe_batches:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(x.to(device), capacity=None)
        e = torch.stack([blk.mixer.channel_energy for blk in model.blocks])
        acc = e if acc is None else acc + e
    for blk in model.blocks:
        blk.mixer.capture_channel_energy = False
    return acc / len(probe_batches)

def stable_order(e: torch.Tensor, deadband: float) -> torch.Tensor:
    order = list(range(len(e)))
    ev = e.tolist()
    changed = True
    while changed:
        changed = False
        for j in range(1, len(order)):
            a, b = (order[j - 1], order[j])
            if ev[b] > ev[a] * (1.0 + deadband):
                order[j - 1], order[j] = (b, a)
                changed = True
    return torch.tensor(order, dtype=torch.long)

def resort_model(model, opt, energies, deadband: float=0.0) -> list[dict]:
    log = []
    for i, blk in enumerate(model.blocks):
        if deadband > 0:
            perm = stable_order(energies[i], deadband).to(energies.device)
        else:
            perm = torch.argsort(energies[i], descending=True)
        moved = int((perm != torch.arange(len(perm), device=perm.device)).sum())
        if moved:
            permute_layer_channels(blk.mixer, perm, opt)
        log.append({'layer': i, 'moved': moved, 'perm': perm.tolist(), 'energy': [round(v, 6) for v in energies[i].tolist()]})
    return log

def _selftest() -> None:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from selective_spectral_v2 import SelectiveSpectralV2
    torch.manual_seed(197)
    m = SelectiveSpectralV2(64, k_max=8, r_modes=4, use_zgate=True, use_conv=True, chunk_size=16).float().cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    x = torch.randn(2, 64, 64, device='cuda')
    with torch.inference_mode():
        full_before = m(x)
        trunc_before = m(x, capacity=3)
    perm = torch.randperm(8)
    permute_layer_channels(m, perm)
    with torch.inference_mode():
        full_after = m(x)
        trunc_after = m(x, capacity=3)
    e_full = (full_before - full_after).abs().max().item()
    e_trunc = (trunc_before - trunc_after).abs().max().item()
    ok = e_full < 1e-05 and e_trunc > 0.001
    print(f"[T4 perm-invariance] full-K diff={e_full:.3e} (need <1e-5), K=3 diff={e_trunc:.3e} (need >1e-3)  {('PASS' if ok else 'FAIL')}", flush=True)
    if not ok:
        raise SystemExit('GSBD SELFTEST FAILED')
if __name__ == '__main__':
    _selftest()
