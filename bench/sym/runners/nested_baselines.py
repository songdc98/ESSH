import copy
import math
import torch
from torch import nn
from block_v2 import MambaBlock, mamba3_heads_forward, shrink_mamba3_heads
import torch.nn.functional as F
from export_tiers import ffn_width

def retained_heads(mixer, capacity, k_max, version, exponent=0.5):
    if capacity is None or capacity >= k_max:
        return mixer.nheads
    frac = max(1, int(capacity)) / k_max
    if version == 3:
        return max(1, min(mixer.nheads, round(mixer.nheads * frac ** exponent)))
    return max(1, min(mixer.nheads, round(mixer.nheads * frac)))

class NestedMamba3Block(MambaBlock):

    def forward(self, x, capacity, ffn_capacity=None):
        if self.posthoc_heads is not None or self.posthoc_ffn is not None:
            return super().forward(x, capacity, ffn_capacity)
        nh = retained_heads(self.mixer, capacity, self.k_max, 3, self.head_fraction_exponent)
        h = self.norm1(x)
        x = x + (mamba3_heads_forward(self.mixer, h, nh) if nh < self.mixer.nheads else self.mixer(h))
        if self.mamba_no_ffn:
            return x
        fk = capacity if ffn_capacity is None else ffn_capacity
        frac = 1.0 if fk is None or not self.mamba_elastic else min(1.0, max(1, int(fk)) / self.k_max) ** self.ffn_frac_exp
        return x + self.ffn(self.norm2(x), frac, K=fk, slice_grad_scale=self.slice_grad_scale if self.training else 1.0)

class AlignedProjection(nn.Linear):

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        padding = -self.out_features % 8
        return F.pad(y, (0, padding))[..., :self.out_features] if padding else y

def mamba2_heads_forward_aligned(m, u, nh):
    from einops import rearrange
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
    from mamba_ssm.modules import mamba2 as module
    assert m.d_ssm == m.d_inner and (not m.D_has_hdim) and m.rmsnorm and (not m.norm_before_gate)
    p, ds, g, di = (m.headdim, m.d_state, m.ngroups, m.d_ssm)
    assert 1 <= nh <= m.nheads
    active = nh * p
    dev = m.in_proj.weight.device
    length = u.shape[1]
    ar = torch.arange(active, device=dev)
    bc = torch.arange(2 * g * ds, device=dev)
    rows = torch.cat([ar, di + ar, 2 * di + bc, 2 * di + 2 * g * ds + torch.arange(nh, device=dev)])
    zx = F.linear(u, m.in_proj.weight.index_select(0, rows))
    z, xbc, dt = torch.split(zx, [active, active + 2 * g * ds, nh], dim=-1)
    xbc = xbc.contiguous()
    cr = torch.cat([ar, di + bc])
    cw = m.conv1d.weight.index_select(0, cr)
    cb = m.conv1d.bias.index_select(0, cr) if m.conv1d.bias is not None else None
    conv = getattr(module, 'causal_conv1d_fn', None)
    if conv is not None:
        xbc = conv(xbc.transpose(1, 2), rearrange(cw, 'd 1 w -> d w'), bias=cb, activation=m.activation).transpose(1, 2)
    else:
        xbc = m.act(F.conv1d(xbc.transpose(1, 2), cw, cb, padding=m.d_conv - 1, groups=cw.shape[0]).transpose(1, 2)[:, :length])
    x, B, C = torch.split(xbc, [active, g * ds, g * ds], dim=-1)
    kw = {} if m.dt_limit == (0.0, float('inf')) else dict(dt_limit=m.dt_limit)
    y = mamba_chunk_scan_combined(rearrange(x, 'b l (h p) -> b l h p', p=p), dt, -torch.exp(m.A_log[:nh].float()), rearrange(B, 'b l (g n) -> b l g n', g=g), rearrange(C, 'b l (g n) -> b l g n', g=g), chunk_size=m.chunk_size, D=m.D[:nh], z=None, dt_bias=m.dt_bias[:nh], dt_softplus=True, **kw)
    y = rearrange(y, 'b l h p -> b l (h p)')
    bias = getattr(m.norm, 'bias', None)
    y = rmsnorm_fn(y, m.norm.weight[:active], None if bias is None else bias[:active], z=z, eps=m.norm.eps, group_size=active, norm_before_gate=False)
    return F.linear(y, m.out_proj.weight[:, :active])

class NestedMamba2Block(MambaBlock):

    def forward(self, x, capacity, ffn_capacity=None):
        assert self.mamba_no_ffn, 'This adapter expects the pure MatMamba architecture.'
        nh = retained_heads(self.mixer, capacity, self.k_max, 2)
        h = self.norm1(x)
        return x + (mamba2_heads_forward_aligned(self.mixer, h, nh) if nh < self.mixer.nheads else self.mixer(h))

@torch.no_grad()
def shrink_mamba2_heads(m, nh):
    assert m.d_ssm == m.d_inner and (not m.D_has_hdim) and m.rmsnorm and (not m.norm_before_gate)
    assert m.ngroups == 1
    if nh == m.nheads:
        return
    assert 1 <= nh < m.nheads
    old_di = m.d_ssm
    p = m.headdim
    di = nh * p
    ds = m.d_state
    g = m.ngroups
    dev = m.in_proj.weight.device
    dtype = m.in_proj.weight.dtype
    ar = torch.arange(di, device=dev)
    bc = torch.arange(2 * g * ds, device=dev)
    rows = torch.cat([ar, old_di + ar, 2 * old_di + bc, 2 * old_di + 2 * g * ds + torch.arange(nh, device=dev)])
    lin = AlignedProjection(m.d_model, rows.numel(), bias=m.in_proj.bias is not None, device=dev, dtype=dtype)
    lin.weight.copy_(m.in_proj.weight.index_select(0, rows))
    if lin.bias is not None:
        lin.bias.copy_(m.in_proj.bias.index_select(0, rows))
    m.in_proj = lin
    lin = nn.Linear(di, m.d_model, bias=m.out_proj.bias is not None, device=dev, dtype=dtype)
    lin.weight.copy_(m.out_proj.weight[:, :di])
    if lin.bias is not None:
        lin.bias.copy_(m.out_proj.bias)
    m.out_proj = lin
    crow = torch.cat([ar, old_di + bc])
    channels = di + 2 * g * ds
    conv = nn.Conv1d(channels, channels, m.d_conv, groups=channels, padding=m.d_conv - 1, bias=m.conv1d.bias is not None, device=dev, dtype=dtype)
    conv.weight.copy_(m.conv1d.weight.index_select(0, crow))
    if conv.bias is not None:
        conv.bias.copy_(m.conv1d.bias.index_select(0, crow))
    m.conv1d = conv
    for name in ['A_log', 'D', 'dt_bias']:
        value = nn.Parameter(getattr(m, name)[:nh].clone())
        value._no_weight_decay = True
        setattr(m, name, value)
    m.norm.weight = nn.Parameter(m.norm.weight[:di].clone())
    if getattr(m.norm, 'bias', None) is not None:
        m.norm.bias = nn.Parameter(m.norm.bias[:di].clone())
    m.norm.group_size = di
    m.d_inner = m.d_ssm = di
    m.nheads = nh
    m.expand = di / m.d_model
    if nh % 8:
        m.use_mem_eff_path = False

@torch.no_grad()
def shrink_ffn(ffn, width):
    if width == ffn.d_ff:
        return
    assert 64 <= width < ffn.d_ff and (not ffn.adapters) and (not ffn.tier_scale)
    dev = ffn.w_gate.weight.device
    dtype = ffn.w_gate.weight.dtype
    d = ffn.w_gate.in_features
    for name in ['w_gate', 'w_up']:
        layer = nn.Linear(d, width, bias=False, device=dev, dtype=dtype)
        layer.weight.copy_(getattr(ffn, name).weight[:width])
        setattr(ffn, name, layer)
    layer = nn.Linear(width, d, bias=False, device=dev, dtype=dtype)
    layer.weight.copy_(ffn.w_down.weight[:, :width])
    ffn.w_down = layer
    ffn.act_sq = ffn.act_sq[:width].clone()
    ffn.d_ff = width
    ffn.track_importance = False

@torch.no_grad()
def export_baseline(model, capacity):
    child = copy.deepcopy(model).eval()
    cfg = copy.deepcopy(model.cfg)
    version = int(cfg['mamba_version'])
    width = ffn_width(cfg, capacity)
    counts = []
    for block in child.blocks:
        if isinstance(block, MambaBlock):
            nh = retained_heads(block.mixer, capacity, cfg['k_max'], version, cfg.get('mixer_frac_exp', 0.5))
            (shrink_mamba3_heads if version == 3 else shrink_mamba2_heads)(block.mixer, nh)
            counts.append(nh)
        if hasattr(block, 'ffn'):
            shrink_ffn(block.ffn, width)
    assert counts and len(set(counts)) == 1
    cfg.update(nested_export_heads=counts[0], d_ff=width, exported_from_capacity=int(capacity))
    child.cfg = cfg
    return child

def retained_parameter_count(model, capacity):
    cfg = model.cfg
    version = int(cfg['mamba_version'])
    width = ffn_width(cfg, capacity)
    total = sum((p.numel() for p in model.parameters()))
    for block in model.blocks:
        if isinstance(block, MambaBlock):
            m = block.mixer
            H = m.nheads
            p = m.headdim
            d = m.d_model
            nh = retained_heads(m, capacity, cfg['k_max'], version, cfg.get('mixer_frac_exp', 0.5))
            if version == 3:
                assert not m.is_mimo and (not m.is_outproj_norm)
                per_head = (3 * p + 3) * d + 2 + (m.B_bias.numel() + m.C_bias.numel()) // H
            else:
                assert m.d_ssm == m.d_inner and m.ngroups == 1 and (not m.D_has_hdim) and m.rmsnorm
                per_head = (3 * p + 1) * d + p * m.d_conv + 3 + p
                if m.conv1d.bias is not None:
                    per_head += p
                if m.in_proj.bias is not None:
                    per_head += 2 * p + 1
                if getattr(m.norm, 'bias', None) is not None:
                    per_head += p
            total -= (H - nh) * per_head
        if hasattr(block, 'ffn'):
            f = block.ffn
            total -= (f.d_ff - width) * 3 * f.w_gate.in_features
    return int(total)
