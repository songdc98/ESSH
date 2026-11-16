from __future__ import annotations
import argparse
import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import RMSNorm, SWABlock, V2Block, V2LM, mixer_k
try:
    from export_tiers import ffn_width
except Exception:

    def ffn_width(cfg, K):
        if not cfg.get('elastic_ffn'):
            return cfg['d_ff']
        kmax = cfg['k_max']
        denom = int(cfg.get('ffn_floor_k', 0)) or kmax
        frac = min(1.0, max(1, K) / denom) ** float(cfg.get('ffn_frac_exp', 1.0))
        if frac >= 1.0:
            return cfg['d_ff']
        return max(64, int(cfg['d_ff'] * frac) // 64 * 64)
CFG_1P5B = dict(vocab_size=128256, d_model=2048, n_layers=28, d_ff=5632, k_max=32, r_modes=8, head_dim=64, swa_layers=[9, 19, 27], swa_window=2048, per_mode_gates=True, per_mode_clock=True, use_zgate=False, use_conv=False, backend='ms_ssd', chunk_size=64, tie_emb=True, elastic_ffn=True, ffn_frac_exp=0.8, mixer_frac_exp=0.5, bc_norm_blend=True, trap='mode', slice_grad_scale=0.5)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

def time_events(fn, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in pairs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted((s.elapsed_time(e) for s, e in pairs))
    n = len(ts)
    return {'median_ms': ts[n // 2], 'mean_ms': sum(ts) / n, 'p10_ms': ts[n // 10], 'p90_ms': ts[9 * n // 10]}

def time_events_graph(fn, warmup: int, iters: int) -> dict:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    out = time_events(g.replay, warmup, iters)
    del g
    return out

def build_ours(K: int, device='cuda', dtype=torch.bfloat16):
    Km = mixer_k(CFG_1P5B, K)
    n_ffn = ffn_width(CFG_1P5B, K)
    cfg_k = dict(CFG_1P5B, k_max=Km, d_ff=n_ffn, head_dim=CFG_1P5B['head_dim'])
    torch.manual_seed(1234)
    model = V2LM(cfg_k).to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return (model, cfg_k, Km, n_ffn)

@torch.no_grad()
def init_states_ours(model, B: int, device='cuda', fill='randn', kv_dtype=None, h_dtype=torch.float32):
    kv_dtype = kv_dtype or next(model.parameters()).dtype
    mk = torch.randn if fill == 'randn' else torch.zeros
    layers = []
    for blk in model.blocks:
        if isinstance(blk, SWABlock):
            W, H, hd = (blk.window, blk.n_heads, blk.hd)
            layers.append({'kind': 'swa', 'k': mk(B, H, W, hd, device=device, dtype=kv_dtype), 'v': mk(B, H, W, hd, device=device, dtype=kv_dtype)})
        else:
            m = blk.mixer
            ent = {'kind': 'ssm', 'h': mk(B, m.k_max * m.r, 2, m.P, device=device, dtype=h_dtype)}
            if fill == 'randn':
                ent['h'] *= 0.1
            layers.append(ent)
    return layers

@torch.no_grad()
def mixer_step(m, st: dict, u: torch.Tensor, K: int, t: int) -> torch.Tensor:
    Bsz = u.shape[0]
    P, r = (m.P, m.r)
    v = F.linear(u, m.in_proj.weight[:K * P]).view(Bsz, K, P)
    if getattr(m, 'bc_norm_blend', False):
        vn = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-06).to(v.dtype)
        g = m.v_blend_g[:K].view(1, K, 1)
        v = v + g * (vn - v)
    c_rows = K * r if m.per_mode_clock else K
    clock = F.softplus(F.linear(u, m.dt_proj.weight[:c_rows]) + m.dt_bias[:c_rows]).float()
    c_mode = F.softplus(m.rho_raw[:K]).float()
    if m.per_mode_clock:
        dt_h = (clock.view(Bsz, K, r) + c_mode).reshape(Bsz, K * r)
    else:
        dt_h = (clock.unsqueeze(-1) + c_mode).reshape(Bsz, K * r)
    decay = torch.exp(-dt_h)
    g_rows = K * r if m.per_mode_gates else K
    w_g = 2.0 * torch.sigmoid(F.linear(u, m.write_gate.weight[:g_rows], m.write_gate.bias[:g_rows])).float()
    r_g = 2.0 * torch.sigmoid(F.linear(u, m.read_gate.weight[:g_rows], m.read_gate.bias[:g_rows])).float()
    if not m.per_mode_gates:
        w_g = w_g.repeat_interleave(r, dim=-1)
        r_g = r_g.repeat_interleave(r, dim=-1)
    ang = m.theta[:K].float() * float(t)
    cos_t, sin_t = (torch.cos(ang), torch.sin(ang))
    cc, cs = (m.c_cos[:K].float(), m.c_sin[:K].float())
    b_pos = torch.stack([cos_t, sin_t], dim=-1).reshape(1, K * r, 2)
    c_pos = torch.stack([cc * cos_t - cs * sin_t, cc * sin_t + cs * cos_t], dim=-1).reshape(1, K * r, 2)
    Bvec = b_pos * w_g.unsqueeze(-1)
    Cvec = c_pos * r_g.unsqueeze(-1)
    v_f = v.float()
    v_h = v_f.unsqueeze(2).expand(Bsz, K, r, P).reshape(Bsz, K * r, P)
    hK = st['h'][:, :K * r]
    hK.mul_(decay.unsqueeze(-1).unsqueeze(-1))
    hK.add_(Bvec.unsqueeze(-1) * v_h.unsqueeze(2))
    y = (Cvec.unsqueeze(-1) * hK).sum(2).view(Bsz, K, r, P).sum(2)
    if getattr(m, 'trap', 'none') == 'mode':
        coef = (m.trap_lam[:K].float() * cc * r_g.view(Bsz, K, r) * w_g.view(Bsz, K, r)).sum(-1)
        y = y - coef.unsqueeze(-1) * v_f
    y = y / math.sqrt(K)
    y = y.reshape(Bsz, K * P).to(m.out_proj.weight.dtype)
    return F.linear(y, m.out_proj.weight[:, :K * P])

@torch.no_grad()
def swa_step(blk, st: dict, x: torch.Tensor, t: int) -> torch.Tensor:
    B, d = x.shape
    H, hd, W = (blk.n_heads, blk.hd, blk.window)
    h = blk.norm1(x)
    q, k, v = blk.qkv(h).view(B, 1, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
    ang = blk.rope_inv.reshape(1, 1, 1, -1).float() * float(t)
    cos, sin = (torch.cos(ang), torch.sin(ang))

    def rope(u):
        u1, u2 = u.float().view(B, H, 1, hd // 2, 2).unbind(-1)
        return torch.stack([u1 * cos - u2 * sin, u1 * sin + u2 * cos], dim=-1).view(B, H, 1, hd).to(u.dtype)
    q, k = (rope(q), rope(k))
    slot = int(t) % W
    st['k'][:, :, slot:slot + 1] = k
    st['v'][:, :, slot:slot + 1] = v
    live = int(t) + 1
    if live < W:
        mask = (torch.arange(W, device=x.device) < live).view(1, 1, 1, W)
    else:
        mask = None
    y = F.scaled_dot_product_attention(q, st['k'], st['v'], attn_mask=mask)
    return blk.o(y.transpose(1, 2).reshape(B, d))

@torch.no_grad()
def step_ours(model, layers, tokens: torch.Tensor, K: int, t: int):
    x = model.emb(tokens)
    for blk, st in zip(model.blocks, layers):
        if st['kind'] == 'swa':
            x = x + swa_step(blk, st, x, t)
        else:
            x = x + mixer_step(blk.mixer, st, blk.norm1(x), K, t)
        x = x + blk.ffn(blk.norm2(x), 1.0)
    return model.head(model.norm_f(x))

def ours_mem_breakdown(model, B: int) -> dict:
    weights = sum((p.numel() * p.element_size() for p in model.parameters()))
    state = kv = 0
    for blk in model.blocks:
        if isinstance(blk, SWABlock):
            kv += 2 * B * blk.n_heads * blk.window * blk.hd * 2
        else:
            m = blk.mixer
            state += B * m.k_max * m.r * 2 * m.P * 4
    return {'weights_bytes': weights, 'state_bytes': state, 'kv_bytes': kv}

@torch.no_grad()
def _randomize_spectral(model):
    for blk in model.blocks:
        if not isinstance(blk, V2Block):
            continue
        mx = blk.mixer
        mx.theta.uniform_(0.0, 3.0)
        mx.c_cos.normal_(0.0, 0.5)
        mx.c_sin.normal_(0.0, 0.5)
        mx.rho_raw.normal_(-2.0, 1.0)
        mx.dt_proj.weight.normal_(0.0, 0.02)
        mx.write_gate.weight.normal_(0.0, 0.02)
        mx.write_gate.bias.normal_(0.0, 0.2)
        mx.read_gate.weight.normal_(0.0, 0.02)
        mx.read_gate.bias.normal_(0.0, 0.2)
        if getattr(mx, 'bc_norm_blend', False):
            mx.v_blend_g.uniform_(0.0, 1.0)
        if getattr(mx, 'trap', 'none') == 'mode':
            mx.trap_lam.uniform_(0.2, 0.8)

@torch.no_grad()
def _gate_one(cfg: dict, L: int, B: int, dtype, tol: float) -> dict:
    torch.manual_seed(7)
    model = V2LM(cfg).to(device='cuda', dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _randomize_spectral(model)
    toks = torch.randint(0, cfg['vocab_size'], (B, L), device='cuda')
    K = cfg['k_max']
    ref = model(toks, capacity=K).float()
    layers = init_states_ours(model, B, fill='zeros', kv_dtype=dtype, h_dtype=torch.float32)
    outs = [step_ours(model, layers, toks[:, i], K, i) for i in range(L)]
    got = torch.stack(outs, dim=1).float()
    rel = ((got - ref).abs().max() / ref.abs().max()).item()
    del model, layers
    torch.cuda.empty_cache()
    return {'k_max': K, 'd_ff': cfg['d_ff'], 'L': L, 'B': B, 'dtype': str(dtype), 'rel_max_err': rel, 'tol': tol, 'pass': bool(rel <= tol)}

def run_gate() -> dict:
    base = dict(CFG_1P5B, d_model=768, n_layers=8, d_ff=2048, swa_layers=[3, 7], swa_window=128, vocab_size=1024)
    shapes = {'full_k32': dict(base), 'export_k8': dict(base, k_max=mixer_k(base, 8), d_ff=ffn_width(base, 8))}
    out = {'protocol': 'step vs chunked ms_ssd forward, random tokens', 'shapes': {}}
    ok = True
    for name, cfg in shapes.items():
        try:
            row = _gate_one(cfg, L=256, B=2, dtype=torch.float32, tol=0.002)
        except Exception as exc:
            torch.cuda.empty_cache()
            try:
                row = _gate_one(cfg, L=256, B=2, dtype=torch.bfloat16, tol=0.02)
                row['note'] = 'fp32 forward failed (%s); gate rerun in bf16 with relaxed tol' % str(exc)[:120]
            except Exception as exc2:
                row = {'pass': False, 'error': str(exc2)[:300]}
        out['shapes'][name] = row
        ok &= bool(row.get('pass'))
        print(f'[gate] {name}: {row}', flush=True)
    out['pass'] = ok
    print(f"[gate] {('PASS' if ok else 'FAIL')}", flush=True)
    return out

def run_gate_fused() -> dict:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from decode_fused import FusedV2Decoder, drift_check
    base = dict(CFG_1P5B, d_model=768, n_layers=8, d_ff=2048, swa_layers=[3, 7], swa_window=128, vocab_size=1024)
    shapes = {'full_k32': dict(base), 'export_k8': dict(base, k_max=mixer_k(base, 8), d_ff=ffn_width(base, 8))}
    out = {'protocol': 'fused vs stepper vs chunked ms_ssd forward, fp32 L=256 B=2, rel_max <= 2e-3; drift @1024 <= 1e-5', 'shapes': {}}
    ok = True
    for name, cfg in shapes.items():
        try:
            torch.manual_seed(7)
            model = V2LM(cfg).to(device='cuda', dtype=torch.float32).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            _randomize_spectral(model)
            L, Bsz, K, tol = (256, 2, cfg['k_max'], 0.002)
            toks = torch.randint(0, cfg['vocab_size'], (Bsz, L), device='cuda')
            ref_fwd = model(toks, capacity=K).float()
            lay = init_states_ours(model, Bsz, fill='zeros', kv_dtype=torch.float32)
            got_step = torch.stack([step_ours(model, lay, toks[:, i], K, i) for i in range(L)], dim=1).float()
            dec = FusedV2Decoder(model, K)
            lay2 = init_states_ours(model, Bsz, fill='zeros', kv_dtype=torch.float32)
            got_f = dec.generate_logits(toks, lay2, 0, compiled=False).float()
            lay3 = init_states_ours(model, Bsz, fill='zeros', kv_dtype=torch.float32)
            got_fc = dec.generate_logits(toks, lay3, 0, compiled=True).float()
            den_s = got_step.abs().max()
            den_r = ref_fwd.abs().max()
            row = {'k_max': K, 'd_ff': cfg['d_ff'], 'L': L, 'B': Bsz, 'rel_fused_vs_stepper': ((got_f - got_step).abs().max() / den_s).item(), 'rel_fused_vs_forward': ((got_f - ref_fwd).abs().max() / den_r).item(), 'rel_compiled_vs_stepper': ((got_fc - got_step).abs().max() / den_s).item(), 'drift': drift_check(dec, 1024), 'tol': tol}
            row['pass'] = bool(row['rel_fused_vs_stepper'] <= tol and row['rel_fused_vs_forward'] <= tol and (row['rel_compiled_vs_stepper'] <= tol) and row['drift']['pass'])
            del model, dec, lay, lay2, lay3
            torch.cuda.empty_cache()
        except Exception:
            row = {'pass': False, 'error': traceback.format_exc()[-600:]}
        out['shapes'][name] = row
        ok &= bool(row.get('pass'))
        print(f'[gate_fused] {name}: {row}', flush=True)
    out['pass'] = ok
    print(f"[gate_fused] {('PASS' if ok else 'FAIL')}", flush=True)
    return out

class LocalFFN(nn.Module):

    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class TFBlock(nn.Module):

    def __init__(self, d: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads, self.hd = (n_heads, d // n_heads)
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = LocalFFN(d, d_ff)
        inv = 1.0 / 10000.0 ** (torch.arange(0, self.hd, 2) / self.hd)
        self.register_buffer('rope_inv', inv, persistent=False)

    def _rope_seq(self, t):
        B, H, L, D = t.shape
        pos = torch.arange(L, device=t.device, dtype=torch.float32)
        ang = pos[:, None] * self.rope_inv[None, :].float()
        cos, sin = (torch.cos(ang), torch.sin(ang))
        t1, t2 = t.float().view(B, H, L, D // 2, 2).unbind(-1)
        out = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        return out.view(B, H, L, D).to(t.dtype)

    def forward(self, x):
        B, L, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = (self._rope_seq(q), self._rope_seq(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(B, L, d))
        return x + self.ffn(self.norm2(x))

class TFPP(nn.Module):

    def __init__(self, vocab=128256, d=2048, n_layers=28, n_heads=16, d_ff=5632) -> None:
        super().__init__()
        self.d, self.n_heads, self.hd = (d, n_heads, d // n_heads)
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList((TFBlock(d, n_heads, d_ff) for _ in range(n_layers)))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, toks):
        x = self.emb(toks)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm_f(x))

@torch.no_grad()
def tfpp_step(model, caches, tokens, t: int):
    B = tokens.shape[0]
    H, hd, d = (model.n_heads, model.hd, model.d)
    x = model.emb(tokens)
    for blk, c in zip(model.blocks, caches):
        h = blk.norm1(x)
        q, k, v = blk.qkv(h).view(B, 3, H, hd).permute(1, 0, 2, 3).unbind(0)
        ang = blk.rope_inv.reshape(1, 1, -1).float() * float(t)
        cos, sin = (torch.cos(ang), torch.sin(ang))

        def rope1(u):
            u1, u2 = u.float().view(B, H, hd // 2, 2).unbind(-1)
            return torch.stack([u1 * cos - u2 * sin, u1 * sin + u2 * cos], dim=-1).view(B, H, hd).to(u.dtype)
        q, k = (rope1(q), rope1(k))
        c['k'][:, :, t] = k
        c['v'][:, :, t] = v
        y = F.scaled_dot_product_attention(q.unsqueeze(2), c['k'][:, :, :t + 1], c['v'][:, :, :t + 1])
        x = x + blk.o(y.reshape(B, d))
        x = x + blk.ffn(blk.norm2(x))
    return model.head(model.norm_f(x))

def init_caches_tfpp(model, B: int, t_ctx: int, device='cuda', dtype=torch.bfloat16):
    H, hd = (model.n_heads, model.hd)
    return [{'k': torch.randn(B, H, t_ctx + 1, hd, device=device, dtype=dtype), 'v': torch.randn(B, H, t_ctx + 1, hd, device=device, dtype=dtype)} for _ in model.blocks]

def tfpp_mem_breakdown(model, B: int, t_ctx: int) -> dict:
    weights = sum((p.numel() * p.element_size() for p in model.parameters()))
    kv = len(model.blocks) * 2 * B * model.n_heads * (t_ctx + 1) * model.hd * 2
    return {'weights_bytes': weights, 'state_bytes': 0, 'kv_bytes': kv}

def m3_available():
    import importlib
    mod = importlib.import_module('mamba_ssm.modules.mamba3')
    return mod

class M3Block(nn.Module):

    def __init__(self, mamba3_cls, d, d_ff, mimo, layer_idx, device='cuda', dtype=torch.bfloat16) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.mixer = mamba3_cls(d_model=d, d_state=128, expand=2, headdim=64, ngroups=1, is_mimo=mimo, mimo_rank=4 if mimo else 1, chunk_size=16 if mimo else 64, layer_idx=layer_idx, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d)
        self.ffn = LocalFFN(d, d_ff)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class M3LM(nn.Module):

    def __init__(self, mamba3_cls, mimo: bool, vocab=128256, d=2048, n_layers=28, d_ff=5632, device='cuda', dtype=torch.bfloat16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList((M3Block(mamba3_cls, d, d_ff, mimo, i, device, dtype) for i in range(n_layers)))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, toks):
        x = self.emb(toks)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm_f(x))

@torch.no_grad()
def m3_step(model, caches, tokens):
    x = model.emb(tokens)
    for blk, st in zip(model.blocks, caches):
        y = blk.mixer.step(blk.norm1(x), *st)[0]
        x = x + y
        x = x + blk.ffn(blk.norm2(x))
    return model.head(model.norm_f(x))

def m3_mem_breakdown(model, caches) -> dict:
    weights = sum((p.numel() * p.element_size() for p in model.parameters()))
    state = sum((t.numel() * t.element_size() for st in caches for t in st))
    return {'weights_bytes': weights, 'state_bytes': state, 'kv_bytes': 0}

def _cast_shell_bf16(model):
    model.emb.to(torch.bfloat16)
    model.norm_f.to(torch.bfloat16)
    model.head.to(torch.bfloat16)
    for blk in model.blocks:
        blk.norm1.to(torch.bfloat16)
        blk.norm2.to(torch.bfloat16)
        blk.ffn.to(torch.bfloat16)
    return model

class M2Block(nn.Module):

    def __init__(self, mamba2_cls, d, d_ff, layer_idx, device='cuda', dtype=torch.bfloat16) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.mixer = mamba2_cls(d_model=d, d_state=128, expand=2, headdim=64, ngroups=1, layer_idx=layer_idx, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d)
        self.ffn = LocalFFN(d, d_ff)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class M2LM(nn.Module):

    def __init__(self, mamba2_cls, vocab=128256, d=2048, n_layers=28, d_ff=5632, device='cuda', dtype=torch.bfloat16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList((M2Block(mamba2_cls, d, d_ff, i, device, dtype) for i in range(n_layers)))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, toks):
        x = self.emb(toks)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm_f(x))

@torch.no_grad()
def m2_step(model, caches, tokens):
    x = model.emb(tokens)
    for blk, st in zip(model.blocks, caches):
        y = blk.mixer.step(blk.norm1(x).unsqueeze(1), *st)[0].squeeze(1)
        x = x + y
        x = x + blk.ffn(blk.norm2(x))
    return model.head(model.norm_f(x))

def drive_m2(args, res):
    from mamba_ssm.modules.mamba2 import Mamba2
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update as _ssu
        step_kernels = _ssu is not None
    except Exception:
        step_kernels = False
    res['step_kernels'] = 'official triton selective_state_update' if step_kernels else 'PYTORCH FALLBACK'
    torch.manual_seed(1234)
    model = M2LM(Mamba2).to(device='cuda').eval()
    _cast_shell_bf16(model)
    for p in model.parameters():
        p.requires_grad_(False)
    n_par = sum((p.numel() for p in model.parameters()))
    print(f"[m2step] params={n_par / 1000000.0:.1f}M (Samba-style 28L: official Mamba2 mixer d_state=128 expand=2 headdim=64 + SwiGLU 5632 FFN); step kernels: {res['step_kernels']}", flush=True)
    res['prefill'], res['decode'] = ([], [])
    try:
        pf = measure_prefill(model, 128256, args.prefill_b, 2048)
        pf.update(model='m2step', params=n_par)
        res['prefill'].append(pf)
    except Exception as exc:
        res['prefill'].append({'model': 'm2step', 'status': 'error', 'note': str(exc)[:300]})

    def mk(B):
        return [list(blk.mixer.allocate_inference_cache(B, 1)) for blk in model.blocks]

    def bd_at(B, t):
        c0 = mk(1)
        bd = m3_mem_breakdown(model, c0)
        del c0
        bd['state_bytes'] *= B
        return bd
    for B in args.bs:
        for t in args.ts:
            bd = bd_at(B, t)
            meta = dict(model='m2step', params=n_par, B=B, t=t)
            tok = torch.randint(0, 128256, (B,), device='cuda')
            cell = run_cell(lambda B=B: mk(B), lambda st, tok=tok: lambda: m2_step(model, st, tok), bd, meta, args.warmup, args.iters, args.graph)
            res['decode'].append(cell)
    if args.bmax:

        def _cell(B, t, warmup, iters):
            bd = bd_at(B, t)
            meta = dict(model='m2step', params=n_par, B=B, t=t, probe='bmax')
            tok = torch.randint(0, 128256, (B,), device='cuda')
            return run_cell(lambda: mk(B), lambda st, tok=tok: lambda: m2_step(model, st, tok), bd, meta, warmup, iters, False)
        probe_bmax(res, args.ts, _cell)

def _oom_guard(est_bytes: int) -> str | None:
    total = torch.cuda.get_device_properties(0).total_memory
    if est_bytes > 0.95 * total:
        return f'OOM pre-estimated: need ~{est_bytes / 2 ** 30:.1f} GiB of {total / 2 ** 30:.1f} GiB'
    return None

def run_cell(make_states, step_fn, breakdown: dict, meta: dict, warmup: int, iters: int, use_graph: bool) -> dict:
    cell = dict(meta)
    cell.update(breakdown)
    est = breakdown['weights_bytes'] + breakdown['state_bytes'] + breakdown['kv_bytes'] + 6 * 2 ** 30
    guard = _oom_guard(est)
    if guard:
        cell.update(status='OOM', note=guard)
        print(f'[cell] {meta} -> {guard}', flush=True)
        return cell
    states = None
    try:
        torch.cuda.reset_peak_memory_stats()
        states = make_states()
        fn = step_fn(states)
        fn()
        eager = time_events(fn, warmup, iters)
        cell['step_ms_eager'] = eager['median_ms']
        cell['eager_detail'] = eager
        if use_graph:
            try:
                graph = time_events_graph(fn, warmup, iters)
                cell['step_ms_graph'] = graph['median_ms']
                cell['graph_detail'] = graph
            except Exception as exc:
                cell['step_ms_graph'] = None
                cell['graph_error'] = str(exc)[:200]
        cell['peak_alloc_bytes'] = torch.cuda.max_memory_allocated()
        cell['status'] = 'ok'
        print(f"[cell] {meta} eager={cell['step_ms_eager']:.3f}ms graph={cell.get('step_ms_graph')} peak={cell['peak_alloc_bytes'] / 2 ** 30:.1f}GiB", flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        cell.update(status='OOM', note=str(exc)[:200])
        print(f'[cell] {meta} -> OOM', flush=True)
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            cell.update(status='OOM', note=str(exc)[:200])
            print(f'[cell] {meta} -> OOM', flush=True)
        else:
            cell.update(status='error', note=str(exc)[:300])
            print(f'[cell] {meta} -> error: {exc}', flush=True)
    except Exception as exc:
        cell.update(status='error', note=str(exc)[:300])
        print(f'[cell] {meta} -> error({type(exc).__name__}): {exc}', flush=True)
    finally:
        del states
        torch.cuda.empty_cache()
    return cell

def measure_prefill(fwd, vocab: int, B: int, L: int) -> dict:
    toks = torch.randint(0, vocab, (B, L), device='cuda')
    fn = lambda: fwd(toks)
    fn()
    out = time_events(fn, warmup=3, iters=10)
    ms = out['median_ms']
    return {'B': B, 'L': L, 'median_ms': ms, 'tok_per_s': B * L / (ms * 0.001)}

def probe_bmax(res: dict, ts, run_one, warmup=5, iters=20, gran=256, b_cap=65536) -> None:
    rows, summary = ([], {})
    for t in ts:
        base = [c for c in res.get('decode', []) if c.get('status') == 'ok' and c.get('t') == t and (not c.get('probe'))]
        lo = max((c['B'] for c in base), default=0)
        lo_cell = next((c for c in base if c['B'] == lo), None)
        if lo == 0:
            summary[str(t)] = {'B_max': 0, 'note': 'no grid cell fits'}
            continue
        hi = None
        B = lo * 2
        while B <= b_cap:
            cell = run_one(B, t, warmup, iters)
            rows.append(cell)
            if cell.get('status') == 'ok':
                lo, lo_cell = (B, cell)
                B *= 2
            else:
                hi = B
                break
        if hi is not None:
            while hi - lo > max(gran, lo // 8):
                mid = (lo + hi) // 2 // gran * gran
                if mid <= lo or mid >= hi:
                    break
                cell = run_one(mid, t, warmup, iters)
                rows.append(cell)
                if cell.get('status') == 'ok':
                    lo, lo_cell = (mid, cell)
                else:
                    hi = mid
        ms = (lo_cell or {}).get('step_ms_eager')
        summary[str(t)] = {'B_max': lo, 'step_ms_eager': ms, 'tok_per_s': lo * 1000.0 / ms if ms else None, 'peak_alloc_bytes': (lo_cell or {}).get('peak_alloc_bytes')}
        print(f"[bmax] t={t} -> B_max={lo} ({summary[str(t)]['tok_per_s'] or 0:.0f} tok/s)", flush=True)
    res.setdefault('bmax_probe', []).extend(rows)
    res['bmax_summary'] = summary

def drive_ours(args, res):
    if args.gate:
        try:
            res['gate'] = run_gate()
        except Exception as exc:
            res['gate'] = {'pass': False, 'error': traceback.format_exc()[-800:]}
            print(f'[gate] crashed: {exc}', flush=True)
    if args.gate_only:
        return
    res['prefill'], res['decode'] = ([], [])
    for K in args.ks:
        model, cfg_k, Km, n_ffn = build_ours(K)
        n_par = sum((p.numel() for p in model.parameters()))
        print(f'[ours] K={K} -> Km={Km} ffn={n_ffn} params={n_par / 1000000.0:.1f}M', flush=True)
        try:
            pf = measure_prefill(lambda x: model(x, capacity=Km), cfg_k['vocab_size'], args.prefill_b, 2048)
            pf.update(model=f'ours_K{K}', K=K, Km=Km, params=n_par)
            res['prefill'].append(pf)
        except Exception as exc:
            res['prefill'].append({'model': f'ours_K{K}', 'status': 'error', 'note': str(exc)[:300]})
        for B in args.bs:
            for t in args.ts:
                bd = ours_mem_breakdown(model, B)
                meta = dict(model='ours', K=K, Km=Km, ffn_width=n_ffn, params=n_par, B=B, t=t)
                tok = torch.randint(0, cfg_k['vocab_size'], (B,), device='cuda')
                cell = run_cell(lambda B=B: init_states_ours(model, B), lambda st, tok=tok, Km=Km, t=t: lambda: step_ours(model, st, tok, Km, t), bd, meta, args.warmup, args.iters, args.graph)
                res['decode'].append(cell)
        if args.bmax:

            def _cell(B, t, warmup, iters, K=K, Km=Km, n_ffn=n_ffn, n_par=n_par, model=model, cfg_k=cfg_k):
                bd = ours_mem_breakdown(model, B)
                meta = dict(model='ours', K=K, Km=Km, ffn_width=n_ffn, params=n_par, B=B, t=t, probe='bmax')
                tok = torch.randint(0, cfg_k['vocab_size'], (B,), device='cuda')
                return run_cell(lambda: init_states_ours(model, B), lambda st, tok=tok: lambda: step_ours(model, st, tok, Km, t), bd, meta, warmup, iters, False)
            sub = {'decode': [c for c in res['decode'] if c.get('K') == K]}
            probe_bmax(sub, args.ts, _cell)
            for r in sub.get('bmax_probe', []):
                res.setdefault('bmax_probe', []).append(r)
            res.setdefault('bmax_summary', {})[f'K{K}'] = sub.get('bmax_summary', {})
        del model
        torch.cuda.empty_cache()

def drive_ours_fused(args, res):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from decode_fused import FusedV2Decoder, drift_check
    if args.gate:
        try:
            res['gate'] = run_gate_fused()
        except Exception as exc:
            res['gate'] = {'pass': False, 'error': traceback.format_exc()[-800:]}
            print(f'[gate_fused] crashed: {exc}', flush=True)
    if args.gate_only:
        return
    res['prefill'] = [{'model': 'ours_fused', 'note': 'prefill identical to ours (same weights, chunked ms_ssd forward): see decode_ours prefill rows'}]
    res['decode'], res['drift'] = ([], {})
    compiled = bool(args.fused_compile)
    for K in args.ks:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        model, cfg_k, Km, n_ffn = build_ours(K)
        _randomize_spectral(model)
        n_par = sum((p.numel() for p in model.parameters()))
        dec = FusedV2Decoder(model, Km)
        res['drift'][f'K{K}'] = drift_check(dec, 1024)
        print(f"[ours_fused] K={K} -> Km={Km} ffn={n_ffn} params={n_par / 1000000.0:.1f}M compiled={compiled} drift={res['drift'][f'K{K}']}", flush=True)
        slot = torch.zeros(1, device='cuda', dtype=torch.long)

        def _cell(B, t, warmup, iters, probe=False, use_graph=True, K=K, Km=Km, n_ffn=n_ffn, n_par=n_par, model=model, cfg_k=cfg_k, dec=dec, slot=slot):
            bd = ours_mem_breakdown(model, B)
            meta = dict(model='ours_fused', K=K, Km=Km, ffn_width=n_ffn, params=n_par, B=B, t=t)
            if probe:
                meta['probe'] = 'bmax'
            tok = torch.randint(0, cfg_k['vocab_size'], (B,), device='cuda')
            dec.resync(t)
            W = dec.packs[dec.swa_idx[0]]['W'] if dec.swa_idx else 1
            slot.fill_(int(t) % W)
            return run_cell(lambda: init_states_ours(model, B), lambda st, tok=tok: dec.make_step_fn(tok, st, slot, None, compiled=compiled), bd, meta, warmup, iters, use_graph)
        for B in args.bs:
            for t in args.ts:
                res['decode'].append(_cell(B, t, args.warmup, args.iters))
        if args.bmax:
            sub = {'decode': [c for c in res['decode'] if c.get('K') == K]}
            probe_bmax(sub, args.ts, lambda B, t, w, i: _cell(B, t, w, i, probe=True, use_graph=False))
            for r in sub.get('bmax_probe', []):
                res.setdefault('bmax_probe', []).append(r)
            res.setdefault('bmax_summary', {})[f'K{K}'] = sub.get('bmax_summary', {})
        del model, dec
        torch.cuda.empty_cache()

def drive_tfpp(args, res):
    torch.manual_seed(1234)
    model = TFPP().to(device='cuda', dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_par = sum((p.numel() for p in model.parameters()))
    print(f'[tfpp] params={n_par / 1000000.0:.1f}M', flush=True)
    res['prefill'], res['decode'] = ([], [])
    try:
        pf = measure_prefill(model, 128256, args.prefill_b, 2048)
        pf.update(model='tfpp', params=n_par)
        res['prefill'].append(pf)
    except Exception as exc:
        res['prefill'].append({'model': 'tfpp', 'status': 'error', 'note': str(exc)[:300]})
    for B in args.bs:
        for t in args.ts:
            bd = tfpp_mem_breakdown(model, B, t)
            meta = dict(model='tfpp', params=n_par, B=B, t=t)
            tok = torch.randint(0, 128256, (B,), device='cuda')
            cell = run_cell(lambda B=B, t=t: init_caches_tfpp(model, B, t), lambda st, tok=tok, t=t: lambda: tfpp_step(model, st, tok, t), bd, meta, args.warmup, args.iters, args.graph)
            res['decode'].append(cell)
    if args.bmax:

        def _cell(B, t, warmup, iters):
            bd = tfpp_mem_breakdown(model, B, t)
            meta = dict(model='tfpp', params=n_par, B=B, t=t, probe='bmax')
            tok = torch.randint(0, 128256, (B,), device='cuda')
            return run_cell(lambda: init_caches_tfpp(model, B, t), lambda st, tok=tok: lambda: tfpp_step(model, st, tok, t), bd, meta, warmup, iters, False)
        probe_bmax(res, args.ts, _cell)

def drive_m3(args, res, mimo: bool):
    name = 'm3mimo' if mimo else 'm3siso'
    res['prefill'], res['decode'] = ([], [])
    try:
        mod = m3_available()
    except Exception:
        res['status'] = 'unavailable'
        res['note'] = 'mamba_ssm.modules.mamba3 import failed:\n' + traceback.format_exc()[-500:]
        print(f"[{name}] {res['note']}", flush=True)
        return
    step_ok = getattr(mod, 'mamba3_step_fn', None) is not None
    if not step_ok:
        res['decode_note'] = 'official Mamba3.step needs the CuteDSL kernel (mamba3_step_fn is None: nvidia-cutlass-dsl/quack-kernels not installed in this env); prefill measured, decode grid skipped'
        print(f"[{name}] {res['decode_note']}", flush=True)
    try:
        torch.manual_seed(1234)
        model = M3LM(mod.Mamba3, mimo).to(device='cuda').eval()
        _cast_shell_bf16(model)
        for p in model.parameters():
            p.requires_grad_(False)
    except Exception:
        res['status'] = 'unavailable'
        res['note'] = 'M3LM build failed:\n' + traceback.format_exc()[-500:]
        print(f"[{name}] {res['note']}", flush=True)
        return
    n_par = sum((p.numel() for p in model.parameters()))
    print(f'[{name}] params={n_par / 1000000.0:.1f}M (Samba-style 28L: Mamba3 mixer + SwiGLU 5632 FFN)', flush=True)
    try:
        pf = measure_prefill(model, 128256, args.prefill_b, 2048)
        pf.update(model=name, params=n_par)
        res['prefill'].append(pf)
    except Exception as exc:
        res['prefill'].append({'model': name, 'status': 'error', 'note': str(exc)[:300]})
    if not step_ok:
        return
    for B in args.bs:
        for t in args.ts:

            def mk(B=B):
                return [blk.mixer.allocate_inference_cache(B, 1) for blk in model.blocks]
            caches0 = mk(1)
            bd = m3_mem_breakdown(model, caches0)
            del caches0
            bd['state_bytes'] *= B
            meta = dict(model=name, params=n_par, B=B, t=t)
            tok = torch.randint(0, 128256, (B,), device='cuda')
            cell = run_cell(mk, lambda st, tok=tok: lambda: m3_step(model, st, tok), bd, meta, args.warmup, args.iters, args.graph)
            res['decode'].append(cell)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['ours', 'ours_fused', 'tfpp', 'm2step', 'm3siso', 'm3mimo'])
    ap.add_argument('--gate', type=int, default=0)
    ap.add_argument('--gate-only', type=int, default=0)
    ap.add_argument('--graph', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--prefill-b', type=int, default=8)
    ap.add_argument('--bs', default='1,16,128,512')
    ap.add_argument('--ts', default='2048,8192,32768')
    ap.add_argument('--ks', default='2,4,8,16,32')
    ap.add_argument('--bmax', type=int, default=0)
    ap.add_argument('--fused-compile', type=int, default=1)
    ap.add_argument('--out-dir', default=RESULTS_DIR)
    args = ap.parse_args()
    args.bs = [int(x) for x in args.bs.split(',') if x]
    args.ts = [int(x) for x in args.ts.split(',') if x]
    args.ks = [int(x) for x in args.ks.split(',') if x]
    assert torch.cuda.is_available(), 'needs a GPU'
    dev = torch.cuda.get_device_properties(0)
    res = {'meta': {'model': args.model, 'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'host': socket.gethostname(), 'gpu': dev.name, 'gpu_mem_GiB': round(dev.total_memory / 2 ** 30, 1), 'torch': torch.__version__, 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'cfg_1p5b': CFG_1P5B, 'protocol': {'timing': f'CUDA events + synchronize, warmup {args.warmup}, median of {args.iters}', 'graph_column': bool(args.graph), 'dtype': 'bf16 weights/KV, fp32 SSM state', 'grid': {'B': args.bs, 't': args.ts, 'K': args.ks}, 'bmax': bool(args.bmax), 'fused_compile': bool(args.fused_compile), 'script_version': 'fused-decoder'}}}
    with torch.inference_mode():
        if args.model == 'ours':
            drive_ours(args, res)
        elif args.model == 'ours_fused':
            drive_ours_fused(args, res)
        elif args.model == 'tfpp':
            drive_tfpp(args, res)
        elif args.model == 'm2step':
            drive_m2(args, res)
        else:
            drive_m3(args, res, mimo=args.model == 'm3mimo')
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    tag = os.environ.get('SLURM_JOB_ID') or time.strftime('%Y%m%d_%H%M%S')
    out = Path(args.out_dir) / f'decode_{args.model}_{tag}.json'
    out.write_text(json.dumps(res, indent=1))
    print(f'saved -> {out}', flush=True)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
