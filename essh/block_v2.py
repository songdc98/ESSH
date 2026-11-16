from __future__ import annotations
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from selective_spectral_v2 import SelectiveSpectralV2

class RMSNorm(nn.Module):

    def __init__(self, d: int, eps: float=1e-05) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        w = self.weight
        if x.shape[-1] != w.shape[0]:
            w = w[:x.shape[-1]]
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x * w.float()).to(dtype)
_COMPILE = bool(int(os.environ.get('V2_COMPILE', '0')))

def _maybe_compile(fn):
    if not _COMPILE:
        return fn
    try:
        return torch.compile(fn, dynamic=False)
    except Exception:
        return fn

class SwiGLU(nn.Module):

    def __init__(self, d: int, d_ff: int, tier_widths: dict | None=None, adapter_rank: int=0) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)
        self.tier_scale = nn.ParameterDict()
        self.track_importance = False
        self.register_buffer('act_sq', torch.zeros(d_ff), persistent=True)
        if tier_widths:
            for K, n in tier_widths.items():
                self.tier_scale[f's{K}'] = nn.Parameter(torch.tensor((d_ff / max(1, n)) ** 0.5))
        self.adapters = nn.ParameterDict()
        if adapter_rank and tier_widths:
            r = adapter_rank
            for K, n in tier_widths.items():
                self.adapters[f'ga{K}'] = nn.Parameter(torch.randn(r, d) * 0.01)
                self.adapters[f'gb{K}'] = nn.Parameter(torch.zeros(n, r))
                self.adapters[f'ua{K}'] = nn.Parameter(torch.randn(r, d) * 0.01)
                self.adapters[f'ub{K}'] = nn.Parameter(torch.zeros(n, r))
                self.adapters[f'da{K}'] = nn.Parameter(torch.randn(r, n) * 0.01)
                self.adapters[f'db{K}'] = nn.Parameter(torch.zeros(d, r))

    @staticmethod
    @_maybe_compile
    def _full(x, wg, wu, wd):
        return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

    def forward(self, x: torch.Tensor, frac: float=1.0, K: int | None=None, clean_shared: bool=False, slice_grad_scale: float=1.0, n_units: int | None=None) -> torch.Tensor:
        if n_units is not None and int(n_units) < self.d_ff:
            n = int(n_units)
            h = F.silu(F.linear(x, self.w_gate.weight[:n])) * F.linear(x, self.w_up.weight[:n])
            return F.linear(h, self.w_down.weight[:, :n])
        dw = x.shape[-1]
        if dw != self.w_gate.in_features:
            n = self.d_ff if frac >= 1.0 else max(64, int(self.d_ff * frac) // 64 * 64)
            h = F.silu(F.linear(x, self.w_gate.weight[:n, :dw])) * F.linear(x, self.w_up.weight[:n, :dw])
            return F.linear(h, self.w_down.weight[:dw, :n])
        if frac >= 1.0:
            if not (self.track_importance and self.training):
                return self._full(x, self.w_gate.weight, self.w_up.weight, self.w_down.weight)
            h = F.silu(F.linear(x, self.w_gate.weight)) * F.linear(x, self.w_up.weight)
            with torch.no_grad():
                dims = tuple(range(h.dim() - 1))
                n = 1
                for d_ in dims:
                    n *= h.shape[d_]
                self.act_sq.mul_(0.99).add_(h.detach().pow(2).sum(dim=dims, dtype=torch.float32).div_(n), alpha=0.01)
            return F.linear(h, self.w_down.weight)
        n = max(64, int(self.d_ff * frac) // 64 * 64)
        wg = self.w_gate.weight[:n]
        wu = self.w_up.weight[:n]
        wd = self.w_down.weight[:, :n]
        if clean_shared:
            wg, wu, wd = (wg.detach(), wu.detach(), wd.detach())
        elif slice_grad_scale < 1.0:
            a = slice_grad_scale
            wg = wg * a + wg.detach() * (1 - a)
            wu = wu * a + wu.detach() * (1 - a)
            wd = wd * a + wd.detach() * (1 - a)
        g = F.linear(x, wg)
        u = F.linear(x, wu)
        a = self.adapters
        if K is not None and f'ga{K}' in a:
            g = g + x @ a[f'ga{K}'].T @ a[f'gb{K}'].T
            u = u + x @ a[f'ua{K}'].T @ a[f'ub{K}'].T
        h = F.silu(g) * u
        y = F.linear(h, wd)
        if K is not None and f'da{K}' in a:
            y = y + h @ a[f'da{K}'].T @ a[f'db{K}'].T
        if K is not None and f's{K}' in self.tier_scale:
            y = y * self.tier_scale[f's{K}']
        return y

@torch.no_grad()
def _permute_param(p, perm, dim, opt=None):
    p.data.copy_(p.data.index_select(dim, perm))
    if opt is None:
        return
    st = opt.state.get(p)
    if not st:
        return
    for k in ('exp_avg', 'exp_avg_sq', 'm', 'v', 'buf'):
        t = st.get(k)
        if torch.is_tensor(t) and t.shape == p.shape:
            t.copy_(t.index_select(dim, perm))

@torch.no_grad()
def resort_ffn_units(model, opt=None):
    moved = 0
    for blk in model.blocks:
        ffn = getattr(blk, 'ffn', None)
        if ffn is None or not hasattr(ffn, 'act_sq'):
            continue
        if float(ffn.act_sq.sum()) <= 0.0:
            continue
        col_sq = ffn.w_down.weight.detach().float().pow(2).sum(0)
        perm = torch.argsort(ffn.act_sq * col_sq, descending=True)
        if bool((perm == torch.arange(perm.numel(), device=perm.device)).all()):
            continue
        _permute_param(ffn.w_gate.weight, perm, 0, opt)
        _permute_param(ffn.w_up.weight, perm, 0, opt)
        _permute_param(ffn.w_down.weight, perm, 1, opt)
        ffn.act_sq.copy_(ffn.act_sq.index_select(0, perm))
        moved += 1
    return moved

def mixer_k(cfg, K):
    kmax = int(cfg['k_max'])
    if K is None or cfg.get('mixer_fixed'):
        return kmax
    K = max(1, min(kmax, int(K)))
    b = float(cfg.get('mixer_frac_exp', 1.0))
    if b == 1.0:
        return K
    return max(1, min(kmax, int(round(kmax * (K / kmax) ** b))))

class V2Block(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg['d_model']
        self.norm1 = RMSNorm(d)
        self.mixer = SelectiveSpectralV2(d, k_max=cfg['k_max'], r_modes=cfg['r_modes'], head_dim=cfg.get('head_dim'), use_zgate=cfg.get('use_zgate', True), use_conv=cfg.get('use_conv', True), chunk_size=cfg.get('chunk_size', 64), backend=cfg.get('backend', 'replicated'), per_mode_gates=cfg.get('per_mode_gates', False), per_mode_clock=cfg.get('per_mode_clock', False), zoh_phase=cfg.get('zoh_phase', False), dim_write_gate=cfg.get('dim_write_gate', False), mimo_readout=cfg.get('mimo_readout', False), gate_conv=cfg.get('gate_conv', False), phase_selective=cfg.get('phase_selective', False), phase_offset=cfg.get('phase_offset', False), gated_norm=cfg.get('gated_norm', False), bc_norm=cfg.get('bc_norm', False), bc_norm_skip=cfg.get('bc_norm_skip', 0), bc_norm_blend=cfg.get('bc_norm_blend', False), trap=cfg.get('trap', 'none'), mixer_slice_grad_scale=cfg.get('mixer_slice_grad_scale', 1.0))
        self.norm2 = RMSNorm(d)
        self.elastic_ffn = bool(cfg.get('elastic_ffn'))
        self.ffn_frac_exp = float(cfg.get('ffn_frac_exp', 1.0))
        self.ffn_floor_k = int(cfg.get('ffn_floor_k', 0))
        self.clean_shared = bool(cfg.get('clean_shared'))
        self.slice_grad_scale = float(cfg.get('slice_grad_scale', 1.0))
        rank = int(cfg.get('tier_adapter_rank', 0))
        widths = {}
        if self.elastic_ffn and (rank or cfg.get('ffn_tier_scale')):
            for K in (2, 4, 8, 16):
                fr = self._ffn_frac_static(K, cfg)
                if fr < 1.0:
                    widths[K] = max(64, int(cfg['d_ff'] * fr) // 64 * 64)
        self.ffn = SwiGLU(d, cfg['d_ff'], tier_widths=widths or None, adapter_rank=rank)
        self.eval_ffn_k = None
        self.mixer_fixed = bool(cfg.get('mixer_fixed', False))
        self._kmax = int(cfg['k_max'])
        self.mixer_frac_exp = float(cfg.get('mixer_frac_exp', 1.0))

    @staticmethod
    def _ffn_frac_static(K, cfg):
        denom = int(cfg.get('ffn_floor_k', 0)) or cfg['k_max']
        return min(1.0, max(1, K) / denom) ** float(cfg.get('ffn_frac_exp', 1.0))

    def forward(self, x: torch.Tensor, capacity: int | None, ffn_capacity: int | None=None) -> torch.Tensor:
        if self.mixer_fixed or capacity is None:
            mcap = self.mixer.k_max if self.mixer_fixed else capacity
        elif self.mixer_frac_exp == 1.0:
            mcap = capacity
        else:
            mcap = mixer_k({'k_max': self._kmax, 'mixer_frac_exp': self.mixer_frac_exp}, capacity)
        x = x + self.mixer(self.norm1(x), capacity=mcap, dw=x.shape[-1])
        fk = ffn_capacity if ffn_capacity is not None else capacity if self.eval_ffn_k is None else self.eval_ffn_k
        return x + self.ffn(self.norm2(x), self._ffn_frac(fk), K=fk, clean_shared=self.clean_shared and self.training, slice_grad_scale=self.slice_grad_scale if self.training else 1.0)

    def _ffn_frac(self, capacity: int | None) -> float:
        if not self.elastic_ffn or capacity is None:
            return 1.0
        denom = self.ffn_floor_k if self.ffn_floor_k else self.mixer.k_max
        ratio = min(1.0, max(1, int(capacity)) / denom)
        return ratio ** self.ffn_frac_exp

def _mamba3_row_index(m, heads, device=None):
    H, p, di, ds, g = (m.nheads, m.headdim, m.d_inner, m.d_state, m.num_bc_heads)
    device = m.in_proj.weight.device if device is None else device
    heads = torch.as_tensor(heads, device=device).long()
    blk = (heads[:, None] * p + torch.arange(p, device=device)[None, :]).reshape(-1)
    o_dt = 2 * di + 2 * ds * g
    n_rows = m.in_proj.weight.shape[0]
    rows = torch.cat([blk, di + blk, torch.arange(2 * di, o_dt, device=device), o_dt + heads, o_dt + H + heads, o_dt + 2 * H + heads, torch.arange(o_dt + 3 * H, n_rows, device=device)])
    return (rows, blk)

def mamba3_heads_forward(m, u: torch.Tensor, nh: int) -> torch.Tensor:
    from einops import rearrange
    from mamba_ssm.modules.mamba3 import heavy_tail_activation
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
    assert not m.is_mimo and (not m.is_outproj_norm), 'post-hoc head prefix: SISO Mamba-3 without out-proj norm only'
    H, p, ds, g, na = (m.nheads, m.headdim, m.d_state, m.num_bc_heads, m.num_rope_angles)
    nh = int(nh)
    assert 1 <= nh <= H, f'nh={nh} of {H} heads'
    rows, _ = _mamba3_row_index(m, torch.arange(nh))
    w = m.in_proj.weight.index_select(0, rows)
    zx = F.linear(u, w)
    z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(zx, [nh * p, nh * p, ds * g, ds * g, nh, nh, nh, na], dim=-1)
    z = rearrange(z, 'b l (h p) -> b l h p', p=p)
    x = rearrange(x, 'b l (h p) -> b l h p', p=p)
    B = rearrange(B, 'b l (r g n) -> b l r g n', r=1, g=g)
    C = rearrange(C, 'b l (r g n) -> b l r g n', r=1, g=g)
    trap = rearrange(trap, 'b l h -> b h l')
    _A = -heavy_tail_activation(dd_A.to(torch.float32))
    _A = torch.clamp(_A, max=-m.A_floor)
    DT = F.softplus(dd_dt + m.dt_bias[:nh])
    ADT = _A * DT
    DT = rearrange(DT, 'b l n -> b n l')
    ADT = rearrange(ADT, 'b l n -> b n l')
    angles = angles.unsqueeze(-2).expand(-1, -1, nh, -1).to(torch.float32)
    B = m.B_norm(B)
    C = m.C_norm(C)
    y = mamba3_siso_combined(Q=C.squeeze(2), K=B.squeeze(2), V=x, ADT=ADT, DT=DT, Trap=trap, Q_bias=m.C_bias[:nh].squeeze(1), K_bias=m.B_bias[:nh].squeeze(1), Angles=angles, D=m.D[:nh], Z=z, chunk_size=m.chunk_size, Input_States=None, return_final_states=False, cu_seqlens=None)
    y = rearrange(y, 'b l h p -> b l (h p)')
    return F.linear(y.to(x.dtype), m.out_proj.weight[:, :nh * p])

@torch.no_grad()
def permute_mamba3_heads(m, perm, opt=None) -> None:
    perm = torch.as_tensor(perm, device=m.in_proj.weight.device).long()
    assert perm.numel() == m.nheads and sorted(perm.tolist()) == list(range(m.nheads)), 'not a permutation'
    rows, cols = _mamba3_row_index(m, perm)
    _permute_param(m.in_proj.weight, rows, 0, opt)
    _permute_param(m.out_proj.weight, cols, 1, opt)
    for t in (m.dt_bias, m.D, m.B_bias, m.C_bias):
        _permute_param(t, perm, 0, opt)

@torch.no_grad()
def shrink_mamba3_heads(m, nh: int) -> None:
    nh = int(nh)
    if nh >= m.nheads:
        return
    p = m.headdim
    dev, dt = (m.in_proj.weight.device, m.in_proj.weight.dtype)
    rows, cols = _mamba3_row_index(m, torch.arange(nh))
    new_in = nn.Linear(m.d_model, rows.numel(), bias=False, device=dev, dtype=dt)
    new_in.weight.copy_(m.in_proj.weight.index_select(0, rows))
    m.in_proj = new_in
    new_out = nn.Linear(nh * p, m.d_model, bias=False, device=dev, dtype=dt)
    new_out.weight.copy_(m.out_proj.weight.index_select(1, cols))
    m.out_proj = new_out
    m.dt_bias = nn.Parameter(m.dt_bias[:nh].clone())
    m.dt_bias._no_weight_decay = True
    m.D = nn.Parameter(m.D[:nh].clone())
    m.D._no_weight_decay = True
    m.B_bias = nn.Parameter(m.B_bias[:nh].clone())
    m.C_bias = nn.Parameter(m.C_bias[:nh].clone())
    m.nheads = nh
    m.d_inner = nh * p

def mamba2_heads_forward(m, u: torch.Tensor, nh: int) -> torch.Tensor:
    from einops import rearrange
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
    from mamba_ssm.modules import mamba2 as _m2
    H, p, ds, g, di = (m.nheads, m.headdim, m.d_state, m.ngroups, m.d_ssm)
    assert m.d_ssm == m.d_inner and (not m.D_has_hdim) and m.rmsnorm and (not m.norm_before_gate), 'nested Mamba-2: plain SSD block only'
    nh = int(nh)
    assert 1 <= nh <= H, f'nh={nh} of {H} heads'
    d_i = nh * p
    dev = m.in_proj.weight.device
    L = u.shape[1]
    ar = torch.arange(d_i, device=dev)
    bc = torch.arange(2 * g * ds, device=dev)
    rows = torch.cat([ar, di + ar, 2 * di + bc, 2 * di + 2 * g * ds + torch.arange(nh, device=dev)])
    zxbcdt = F.linear(u, m.in_proj.weight.index_select(0, rows))
    z, xBC, dt = torch.split(zxbcdt, [d_i, d_i + 2 * g * ds, nh], dim=-1)
    crow = torch.cat([ar, di + bc])
    cw = m.conv1d.weight.index_select(0, crow)
    cb = m.conv1d.bias.index_select(0, crow) if m.conv1d.bias is not None else None
    fn = getattr(_m2, 'causal_conv1d_fn', None)
    if fn is not None:
        xBC = fn(xBC.transpose(1, 2), rearrange(cw, 'd 1 w -> d w'), bias=cb, activation=m.activation).transpose(1, 2)
    else:
        xBC = m.act(F.conv1d(xBC.transpose(1, 2), cw, cb, padding=m.d_conv - 1, groups=cw.shape[0]).transpose(1, 2)[:, :L])
    x, B, C = torch.split(xBC, [d_i, g * ds, g * ds], dim=-1)
    A = -torch.exp(m.A_log[:nh].float())
    kw = {} if m.dt_limit == (0.0, float('inf')) else dict(dt_limit=m.dt_limit)
    y = mamba_chunk_scan_combined(rearrange(x, 'b l (h p) -> b l h p', p=p), dt, A, rearrange(B, 'b l (g n) -> b l g n', g=g), rearrange(C, 'b l (g n) -> b l g n', g=g), chunk_size=m.chunk_size, D=m.D[:nh], z=None, dt_bias=m.dt_bias[:nh], dt_softplus=True, **kw)
    y = rearrange(y, 'b l h p -> b l (h p)')
    nb = getattr(m.norm, 'bias', None)
    y = rmsnorm_fn(y, m.norm.weight[:d_i], None if nb is None else nb[:d_i], z=z, eps=m.norm.eps, group_size=d_i, norm_before_gate=False)
    return F.linear(y, m.out_proj.weight[:, :d_i])

class MambaBlock(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg['d_model']
        self.norm1 = RMSNorm(d)
        which = cfg.get('mamba_version', 2)
        if which == 3:
            from mamba_ssm.modules.mamba3 import Mamba3
            self.mixer = Mamba3(d_model=d, d_state=128, expand=2, headdim=cfg.get('mamba_headdim', 64), ngroups=1, chunk_size=64, mimo_rank=1)
        else:
            try:
                import selective_scan_cuda
            except ImportError:
                import sys as _sys
                import types as _types
                _sys.modules.setdefault('selective_scan_cuda', _types.ModuleType('selective_scan_cuda'))
            from mamba_ssm.modules.mamba2 import Mamba2
            self.mixer = Mamba2(d_model=d, headdim=int(cfg.get('mamba_headdim') or 64))
            from mamba_ssm.modules import mamba2 as _m2
            if getattr(_m2, 'causal_conv1d_fn', None) is None:
                self.mixer.use_mem_eff_path = False
        self.mamba_nested = bool(cfg.get('mamba_nested'))
        self.mamba_no_ffn = bool(cfg.get('mamba_no_ffn'))
        if not self.mamba_no_ffn:
            self.norm2 = RMSNorm(d)
            self.ffn = SwiGLU(d, cfg['d_ff'])
        self.mamba_elastic = bool(cfg.get('mamba_elastic'))
        self.ffn_frac_exp = float(cfg.get('ffn_frac_exp', 1.0))
        self.k_max = cfg['k_max']
        self.slice_grad_scale = float(cfg.get('slice_grad_scale', 1.0))
        self.posthoc_heads = None
        self.posthoc_ffn = None
        _pe = cfg.get('posthoc_export') or {}
        if which == 3 and _pe.get('mamba_heads'):
            shrink_mamba3_heads(self.mixer, int(_pe['mamba_heads']))

    def forward(self, x: torch.Tensor, capacity: int | None, ffn_capacity: int | None=None) -> torch.Tensor:
        ph, pf = (self.posthoc_heads, self.posthoc_ffn)
        if ph is not None or pf is not None:
            h = self.norm1(x)
            if ph is not None and int(ph) < self.mixer.nheads:
                x = x + mamba3_heads_forward(self.mixer, h, int(ph))
            else:
                x = x + self.mixer(h)
            return x + self.ffn(self.norm2(x), n_units=pf)
        h = self.norm1(x)
        if self.mamba_nested and capacity is not None and (int(capacity) < self.k_max):
            nh = max(1, int(round(self.mixer.nheads * int(capacity) / self.k_max)))
            x = x + (mamba2_heads_forward(self.mixer, h, nh) if nh < self.mixer.nheads else self.mixer(h))
        else:
            x = x + self.mixer(h)
        if self.mamba_no_ffn:
            return x
        if not self.mamba_elastic or capacity is None:
            return x + self.ffn(self.norm2(x))
        frac = min(1.0, max(1, int(capacity)) / self.k_max) ** self.ffn_frac_exp
        return x + self.ffn(self.norm2(x), frac, K=capacity, slice_grad_scale=self.slice_grad_scale if self.training else 1.0)

def _import_gated_deltanet():
    import sys

    class _HideMambaSSM:

        def find_spec(self, name, path=None, target=None):
            if name == 'mamba_ssm' or name.startswith('mamba_ssm.'):
                raise ImportError('mamba_ssm hidden while importing fla')
            return None
    hider = _HideMambaSSM()
    sys.meta_path.insert(0, hider)
    try:
        from fla.layers.gated_deltanet import GatedDeltaNet
    finally:
        sys.meta_path.remove(hider)
    return GatedDeltaNet

class GDNBlock(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        GatedDeltaNet = _import_gated_deltanet()
        d = cfg['d_model']
        self.norm1 = RMSNorm(d)
        hd = int(cfg.get('gdn_head_dim') or 256)
        nh = int(cfg.get('gdn_heads') or 0) or max(1, round(0.75 * d / hd))
        self.mixer = GatedDeltaNet(hidden_size=d, expand_v=float(cfg.get('gdn_expand_v', 2.0)), head_dim=hd, num_heads=int(nh), mode='chunk', use_short_conv=True, conv_size=4, norm_eps=1e-05)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, cfg['d_ff'])
        self.k_max = cfg['k_max']

    def forward(self, x: torch.Tensor, capacity: int | None, ffn_capacity: int | None=None) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))[0]
        return x + self.ffn(self.norm2(x))

def _windowed_attention_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: int) -> torch.Tensor:
    B, H, L, D = q.shape
    out = torch.empty_like(q)
    for s0 in range(0, L, W):
        e = min(s0 + W, L)
        k0 = max(0, s0 - W + 1)
        iq = torch.arange(s0, e, device=q.device)[:, None]
        jk = torch.arange(k0, e, device=q.device)[None, :]
        mask = (iq >= jk) & (iq - jk < W)
        out[:, :, s0:e] = F.scaled_dot_product_attention(q[:, :, s0:e], k[:, :, k0:e], v[:, :, k0:e], attn_mask=mask)
    return out

class SWABlock(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg['d_model']
        self.n_heads = max(1, d // 64)
        self.hd = d // self.n_heads
        assert self.hd * self.n_heads == d
        self.window = cfg.get('_layer_window') or cfg.get('swa_window', 512)
        self.kv_heads = int(cfg.get('swa_kv_heads') or 0) or self.n_heads
        assert self.n_heads % self.kv_heads == 0
        self.elastic_ffn = bool(cfg.get('elastic_ffn'))
        self.ffn_frac_exp = float(cfg.get('ffn_frac_exp', 1.0))
        self.ffn_floor_k = int(cfg.get('ffn_floor_k', 0))
        self.k_max = cfg['k_max']
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, d + 2 * self.kv_heads * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.clean_shared = bool(cfg.get('clean_shared'))
        self.slice_grad_scale = float(cfg.get('slice_grad_scale', 1.0))
        _rank = int(cfg.get('tier_adapter_rank', 0))
        _w = {}
        if cfg.get('elastic_ffn') and (_rank or cfg.get('ffn_tier_scale')):
            for _K in (2, 4, 8, 16):
                _fr = min(1.0, _K / cfg['k_max']) ** float(cfg.get('ffn_frac_exp', 1.0))
                if _fr < 1.0:
                    _w[_K] = max(64, int(cfg['d_ff'] * _fr) // 64 * 64)
        self.ffn = SwiGLU(d, cfg['d_ff'], tier_widths=_w or None, adapter_rank=_rank)
        self.eval_ffn_k = None
        self.long_chunked = bool(cfg.get('swa_long_chunked', False))
        inv = 1.0 / 10000.0 ** (torch.arange(0, self.hd, 2) / self.hd)
        self.register_buffer('rope_inv', inv, persistent=False)
        self.posthoc_heads = None
        self.posthoc_ffn = None
        _pe = cfg.get('posthoc_export') or {}
        if _pe.get('swa_heads') and int(_pe['swa_heads']) < self.n_heads:
            assert self.kv_heads == self.n_heads, 'post-hoc export: MHA only'
            self.n_heads = self.kv_heads = int(_pe['swa_heads'])
            self.qkv = nn.Linear(d, 3 * self.n_heads * self.hd, bias=False)
            self.o = nn.Linear(self.n_heads * self.hd, d, bias=False)

    def _rope(self, t: torch.Tensor) -> torch.Tensor:
        B, H, L, D = t.shape
        pos = torch.arange(L, device=t.device, dtype=torch.float32)
        ang = pos[:, None] * self.rope_inv[None, :]
        cos, sin = (torch.cos(ang), torch.sin(ang))
        t1, t2 = t.float().view(B, H, L, D // 2, 2).unbind(-1)
        out = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        return out.view(B, H, L, D).to(t.dtype)

    def forward(self, x: torch.Tensor, capacity: int | None, ffn_capacity: int | None=None) -> torch.Tensor:
        B, L, d = x.shape
        h = self.norm1(x)
        dfull = self.qkv.in_features
        ph = self.posthoc_heads
        _ph_on = ph is not None and int(ph) < self.n_heads and (d == dfull)
        if _ph_on:
            if self.kv_heads != self.n_heads:
                raise RuntimeError('post-hoc head prefix needs MHA')
            nh = int(ph)
            W = self.qkv.weight
            w = torch.cat([W[:nh * self.hd], W[d:d + nh * self.hd], W[2 * d:2 * d + nh * self.hd]], 0)
            q, k, v = F.linear(h, w).view(B, L, 3, nh, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        elif d != dfull:
            nh = max(1, d // self.hd)
            w = self.qkv.weight.view(3, dfull, dfull)[:, :nh * self.hd, :d]
            qkv = F.linear(h, w.reshape(3 * nh * self.hd, d))
            q, k, v = qkv.view(B, L, 3, nh, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            nh = self.n_heads
            if self.kv_heads == nh:
                q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
            else:
                nk = self.kv_heads
                qkv = self.qkv(h)
                q = qkv[..., :d].view(B, L, nh, self.hd).transpose(1, 2)
                k = qkv[..., d:d + nk * self.hd].view(B, L, nk, self.hd).transpose(1, 2)
                v = qkv[..., d + nk * self.hd:].view(B, L, nk, self.hd).transpose(1, 2)
        if d != dfull and self.kv_heads != self.n_heads:
            raise RuntimeError('GQA + width-elastic narrow path not supported')
        q, k = (self._rope(q), self._rope(k))
        if self.kv_heads != nh and (not _ph_on):
            k = k.repeat_interleave(nh // self.kv_heads, dim=1)
            v = v.repeat_interleave(nh // self.kv_heads, dim=1)
        if self.window >= L:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif getattr(self, 'long_chunked', False):
            y = _windowed_attention_chunked(q, k, v, self.window)
        else:
            idx = torch.arange(L, device=x.device)
            mask = (idx[:, None] >= idx[None, :]) & (idx[:, None] - idx[None, :] < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        yflat = y.transpose(1, 2).reshape(B, L, nh * self.hd)
        y = self.o(yflat) if d == dfull and nh == self.n_heads else F.linear(yflat, self.o.weight[:d, :nh * self.hd])
        x = x + y
        fk = ffn_capacity if ffn_capacity is not None else capacity if self.eval_ffn_k is None else self.eval_ffn_k
        frac = 1.0
        if self.elastic_ffn and fk is not None:
            frac = min(1.0, max(1, int(fk)) / self.k_max) ** self.ffn_frac_exp
        return x + self.ffn(self.norm2(x), frac, K=fk, clean_shared=getattr(self, 'clean_shared', False) and self.training, slice_grad_scale=getattr(self, 'slice_grad_scale', 1.0) if self.training else 1.0, n_units=self.posthoc_ffn)

@torch.no_grad()
def permute_swa_heads(blk, perm, opt=None) -> None:
    nh, hd, d = (blk.n_heads, blk.hd, blk.qkv.in_features)
    assert blk.kv_heads == nh, 'head permutation: MHA only'
    perm = torch.as_tensor(perm, device=blk.qkv.weight.device).long()
    assert perm.numel() == nh and sorted(perm.tolist()) == list(range(nh)), 'not a permutation'
    cols = (perm[:, None] * hd + torch.arange(hd, device=perm.device)[None, :]).reshape(-1)
    rows = torch.cat([cols, d + cols, 2 * d + cols])
    _permute_param(blk.qkv.weight, rows, 0, opt)
    _permute_param(blk.o.weight, cols, 1, opt)

def set_posthoc_mask(model, mask: dict | None) -> None:
    mh = None if mask is None else mask.get('mamba_heads')
    sh = None if mask is None else mask.get('swa_heads')
    fw = None if mask is None else mask.get('ffn_width')
    for mod in model.modules():
        if isinstance(mod, MambaBlock):
            mod.posthoc_heads = None if mh is None else int(mh)
            mod.posthoc_ffn = None if fw is None else int(fw)
        elif isinstance(mod, SWABlock):
            mod.posthoc_heads = None if sh is None else int(sh)
            mod.posthoc_ffn = None if fw is None else int(fw)

class FactorizedVocab(nn.Module):

    def __init__(self, vocab: int, d: int, rank: int | None=None) -> None:
        super().__init__()
        self.vocab, self.d = (vocab, d)
        self.rank = int(rank or d)
        self.E = nn.Parameter(torch.empty(vocab, self.rank))
        self.P = nn.Parameter(torch.zeros(self.rank, d))
        self.register_buffer('act_sq', torch.zeros(self.rank), persistent=True)
        self.track_importance = False
        nn.init.normal_(self.E, std=0.02)
        with torch.no_grad():
            n = min(self.rank, d)
            self.P[:n, :n] = torch.eye(n)

    def rank_for(self, R_K: int | None) -> int:
        if R_K is None or R_K >= self.rank:
            return self.rank
        return max(32, int(R_K))

    def embed(self, tokens: torch.Tensor, R_K: int | None) -> torch.Tensor:
        r = self.rank_for(R_K)
        return F.embedding(tokens, self.E[:, :r]) @ self.P[:r]

    def logits(self, h: torch.Tensor, R_K: int | None) -> torch.Tensor:
        r = self.rank_for(R_K)
        z = F.linear(h, self.P[:r])
        if self.track_importance and self.training and (r == self.rank):
            with torch.no_grad():
                dims = tuple(range(z.dim() - 1))
                self.act_sq.mul_(0.99).add_(z.detach().float().pow(2).mean(dim=dims), alpha=0.01)
        return F.linear(z, self.E[:, :r])

@torch.no_grad()
def resort_vocab_rank(model, opt=None):
    fv = getattr(model, 'vocab', None)
    if fv is None or float(fv.act_sq.sum()) <= 0.0:
        return 0
    imp = fv.act_sq * fv.E.detach().float().pow(2).sum(0)
    perm = torch.argsort(imp, descending=True)
    if bool((perm == torch.arange(perm.numel(), device=perm.device)).all()):
        return 0
    _permute_param(fv.E, perm, 1, opt)
    _permute_param(fv.P, perm, 0, opt)
    fv.act_sq.copy_(fv.act_sq.index_select(0, perm))
    return 1

class V2LM(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d, n_layers = (cfg['d_model'], cfg['n_layers'])
        self.emb = nn.Embedding(cfg['vocab_size'], d)
        swa_layers = set(cfg.get('swa_layers') or [])
        mixer_cls = MambaBlock if cfg.get('mamba_baseline') else V2Block
        if cfg.get('gdn_baseline') and (not cfg.get('mamba_baseline')):
            mixer_cls = GDNBlock
        per_win = {int(k): int(v) for k, v in (cfg.get('swa_windows') or {}).items()}

        def _mk(i):
            if i not in swa_layers:
                return mixer_cls(cfg)
            if i in per_win:
                c = dict(cfg)
                c['_layer_window'] = per_win[i]
                return SWABlock(c)
            return SWABlock(cfg)
        self.blocks = nn.ModuleList((_mk(i) for i in range(n_layers)))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, cfg['vocab_size'], bias=False)
        self.tie_emb = bool(cfg.get('tie_emb'))
        self.vocab_rank_exp = float(cfg.get('vocab_rank_exp', 0.0))
        self.vocab = FactorizedVocab(cfg['vocab_size'], d) if self.vocab_rank_exp > 0 else None
        std = 0.02
        nn.init.normal_(self.emb.weight, std=std)
        nn.init.normal_(self.head.weight, std=std)
        if self.tie_emb:
            self.head.weight = self.emb.weight
        if self.vocab is not None:
            self.emb.weight = self.vocab.E
            self.head.weight = self.vocab.E
        res_std = std / math.sqrt(2 * n_layers)
        for blk in self.blocks:
            if isinstance(blk, SWABlock):
                nn.init.normal_(blk.qkv.weight, std=std)
                nn.init.normal_(blk.o.weight, std=res_std)
            elif isinstance(blk, MambaBlock):
                nn.init.normal_(blk.mixer.out_proj.weight, std=res_std)
            elif isinstance(blk, GDNBlock):
                nn.init.normal_(blk.mixer.o_proj.weight, std=res_std)
            else:
                nn.init.normal_(blk.mixer.in_proj.weight, std=std)
                nn.init.normal_(blk.mixer.out_proj.weight, std=res_std)
            if not hasattr(blk, 'ffn'):
                continue
            nn.init.normal_(blk.ffn.w_gate.weight, std=std)
            nn.init.normal_(blk.ffn.w_up.weight, std=std)
            nn.init.normal_(blk.ffn.w_down.weight, std=res_std)

    def init_from_fits(self, fits_path: str) -> None:
        for blk in self.blocks:
            if hasattr(blk, 'mixer') and hasattr(blk.mixer, 'init_from_fits'):
                blk.mixer.init_from_fits(fits_path)

    def _vocab_rank(self, capacity: int | None) -> int | None:
        if self.vocab is None or capacity is None:
            return None
        k_max = self.cfg['k_max']
        if capacity >= k_max:
            return None
        frac = (max(1, int(capacity)) / k_max) ** self.vocab_rank_exp
        return max(32, int(self.vocab.rank * frac) // 32 * 32)

    def _tier_width(self, capacity: int | None) -> int | None:
        e = float(self.cfg.get('width_exp', 0.0))
        if e <= 0 or capacity is None:
            return None
        k_max = self.cfg['k_max']
        if capacity >= k_max:
            return None
        d = self.cfg['d_model']
        hd = 64
        w = int(d * (max(1, int(capacity)) / k_max) ** e)
        return max(hd, w // hd * hd)

    def forward(self, tokens: torch.Tensor, capacity: int | None=None, return_hidden: bool=False, ffn_capacity: int | None=None) -> torch.Tensor:
        if return_hidden and (self.vocab is not None or self._tier_width(capacity) is not None or (self.cfg.get('self_similar') and capacity is not None and (capacity < self.cfg['k_max']))):
            raise RuntimeError('return_hidden supports only the plain full-width head path')
        if self.cfg.get('self_similar') and capacity is not None and (capacity < self.cfg['k_max']):
            d, kmax = (self.cfg['d_model'], self.cfg['k_max'])
            P = self.cfg.get('head_dim') or d // kmax
            c = max(1, int(capacity)) / kmax
            dw = max(64, int(d * c ** 0.5) // 64 * 64)
            k_eff = max(1, dw // P)
            x = self.emb(tokens)[..., :dw]
            for blk in self.blocks:
                x = blk(x, k_eff)
            return F.linear(self.norm_f(x), self.head.weight[:, :dw])
        dw = self._tier_width(capacity)
        if dw is not None:
            x = self.emb(tokens)[..., :dw]
            for blk in self.blocks:
                x = blk(x, capacity) if ffn_capacity is None else blk(x, capacity, ffn_capacity)
            return F.linear(self.norm_f(x), self.head.weight[:, :dw])
        if self.vocab is not None:
            r = self._vocab_rank(capacity)
            x = self.vocab.embed(tokens, r)
            for blk in self.blocks:
                x = blk(x, capacity) if ffn_capacity is None else blk(x, capacity, ffn_capacity)
            return self.vocab.logits(self.norm_f(x), r)
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x, capacity) if ffn_capacity is None else blk(x, capacity, ffn_capacity)
        h = self.norm_f(x)
        if return_hidden:
            return h
        return self.head(h)
