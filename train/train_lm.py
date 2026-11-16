from __future__ import annotations
import argparse
import contextlib
import json
import os
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import V2LM
from block_v2 import resort_ffn_units, resort_vocab_rank
from block_v2 import set_posthoc_mask
from distill_chunked import chunked_ce_distill_loss
import gsbd
from act_ckpt import apply_act_checkpoint, ActSqGuard
MODEL_VOCAB = 50304
import torch.distributed as dist

def canonical_state_dict(model):
    return {k.replace('._orig_mod.', '.').removeprefix('_orig_mod.'): v for k, v in model.state_dict().items()}

def compile_blocks(model):
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    for i, blk in enumerate(model.blocks):
        model.blocks[i] = torch.compile(blk, dynamic=False)
    return model

class _ResidualStack(torch.nn.Module):

    def __init__(self, blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x, capacity):
        for blk in self.blocks:
            x = blk(x, capacity)
        return x

def compile_model_stack(model, verbose=True):
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    base = [getattr(b, '_orig_mod', b) for b in model.blocks]
    stack = torch.compile(_ResidualStack(base), dynamic=False)
    eager_forward = model.forward
    k_max = int(model.cfg['k_max'])

    def forward(tokens, capacity=None, return_hidden=False, ffn_capacity=None):
        full = (capacity is None or int(capacity) >= k_max) and (ffn_capacity is None or int(ffn_capacity) >= k_max)
        plain = getattr(model, 'vocab', None) is None and model._tier_width(capacity) is None and (not (model.cfg.get('self_similar') and capacity is not None and (int(capacity) < k_max)))
        if not (full and plain):
            return eager_forward(tokens, capacity=capacity, return_hidden=return_hidden, ffn_capacity=ffn_capacity)
        h = model.norm_f(stack(model.emb(tokens), capacity))
        return h if return_hidden else model.head(h)
    model.forward = forward
    if verbose:
        print(f'residual stack ({len(base)} blocks) wrapped in one torch.compile graph for capacity>=k_max; narrow tiers keep the per-block graphs', flush=True)
    return model

def enable_inductor_autotune(verbose=True):
    import torch._inductor.config as _ind
    _ind.max_autotune = True
    _ind.max_autotune_gemm = True
    tag = os.environ.get('SLURM_JOB_ID') or str(os.getpid())
    for var, stem in (('TORCHINDUCTOR_CACHE_DIR', '/tmp/essh_ind_at'), ('TRITON_CACHE_DIR', '/tmp/essh_trt_at')):
        if not os.environ.get(var):
            os.environ[var] = f'{stem}_{tag}'
    if verbose:
        print(f"[compile-autotune] inductor max_autotune=True max_autotune_gemm=True cache={os.environ['TORCHINDUCTOR_CACHE_DIR']} triton={os.environ['TRITON_CACHE_DIR']}", flush=True)

class GradBucketReducer:

    def __init__(self, model, bucket_mb=25, verbose=True):
        params = [p for p in model.parameters() if p.requires_grad][::-1]
        cap = int(bucket_mb * 1024 * 1024)
        self.buckets, cur, nbytes = ([], [], 0)
        for p in params:
            cur.append(p)
            nbytes += p.numel() * p.element_size()
            if nbytes >= cap:
                self.buckets.append(cur)
                cur, nbytes = ([], 0)
        if cur:
            self.buckets.append(cur)
        self.slot = {}
        for bi, b in enumerate(self.buckets):
            for p in b:
                self.slot[id(p)] = bi
        self.need = [len(b) for b in self.buckets]
        self.seen = [0] * len(self.buckets)
        self.work = []
        self.armed = False
        self.device = params[0].device if params else torch.device('cpu')
        self.verbose = bool(verbose)
        self._hooks = [p.register_post_accumulate_grad_hook(self._ready) for p in params]
        if verbose:
            mb = [sum((p.numel() * p.element_size() for p in b)) / 2 ** 20 for b in self.buckets]
            print(f'[ddp-overlap] {len(self.buckets)} buckets over {len(params)} params, {min(mb):.1f}-{max(mb):.1f} MB (cap {bucket_mb} MB), reverse parameter order', flush=True)

    def arm(self):
        self.armed = True

    def _launch(self, bi):
        grads = [q.grad for q in self.buckets[bi]]
        guard = torch.cuda.device(self.device) if self.device.type == 'cuda' else contextlib.nullcontext()
        with guard:
            flat = torch._utils._flatten_dense_tensors(grads)
            self.work.append((dist.all_reduce(flat, async_op=True), flat, grads))

    def _ready(self, p):
        if not self.armed:
            return
        bi = self.slot[id(p)]
        self.seen[bi] += 1
        if self.seen[bi] == self.need[bi]:
            self._launch(bi)

    def finish(self):
        assert self.armed, '--ddp-overlap: arm() was not called this step'
        late = 0
        for bi in range(len(self.buckets)):
            if self.seen[bi] < self.need[bi]:
                miss = [q for q in self.buckets[bi] if q.grad is None]
                assert not miss, f'--ddp-overlap: {len(miss)} parameter(s) of bucket {bi} have no gradient this step. Every parameter must receive one every step (true under the mixed-microbatch protocol, which runs >=1 k_max microbatch per rank); otherwise ranks reduce different parameter sets, which the flat all-reduce also required'
                self._launch(bi)
                late += 1
        if self.verbose:
            self.verbose = False
            print(f'[ddp-overlap] first step: {len(self.buckets) - late}/{len(self.buckets)} buckets overlapped with backward, {late} flushed after it', flush=True)
        for work, flat, grads in self.work:
            work.wait()
            for g, gs in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g.copy_(gs)
        self.work.clear()
        self.seen = [0] * len(self.buckets)
        self.armed = False

def dist_env():
    if os.environ.get('RANK') is not None:
        dist.init_process_group('nccl')
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        return (dist.get_rank(), dist.get_world_size(), torch.device('cuda', local))
    return (0, 1, torch.device('cuda'))

def parse_budget_2d_mix(spec: str):
    tied, ffn = (0.0, 0.0)
    for part in [x for x in (spec or '').split(',') if x.strip()]:
        k, v = part.split(':')
        v = float(v)
        if k.strip() == 'tied':
            tied = v
        elif k.strip() == 'ffn':
            ffn = v
        else:
            raise ValueError(f'--budget-2d-mix: unknown share {k!r}')
    if tied < 0 or ffn < 0 or tied + ffn > 1.0 + 1e-09:
        raise ValueError('--budget-2d-mix shares must be non-negative and sum to at most 1')
    return (tied, ffn)

def apply_spectral_init_variant(model, mode: str, seed: int=0):
    g = torch.Generator().manual_seed(int(seed))
    mixers = [blk.mixer for blk in model.blocks if hasattr(blk, 'mixer') and hasattr(blk.mixer, 'rho_raw') and hasattr(blk.mixer, 'theta')]
    with torch.no_grad():
        if mode == 'channel-shuffle':
            K = mixers[0].rho_raw.shape[0]
            perm = torch.randperm(K, generator=g)
            for m in mixers:
                for t in (m.rho_raw, m.theta, m.c_cos, m.c_sin):
                    t.copy_(t[perm].clone())
            return perm.tolist()
        if mode == 'random-modes':
            for m in mixers:
                K, r = m.rho_raw.shape
                i_rho, i_th, i_amp = (torch.randperm(K * r, generator=g) for _ in range(3))
                amp = torch.sqrt(m.c_cos ** 2 + m.c_sin ** 2).flatten()[i_amp].view(K, r)
                phase = torch.rand(K, r, generator=g) * 2.0 * math.pi
                m.rho_raw.copy_(m.rho_raw.flatten()[i_rho].view(K, r))
                m.theta.copy_(m.theta.flatten()[i_th].view(K, r))
                m.c_cos.copy_(amp * torch.cos(phase))
                m.c_sin.copy_(amp * torch.sin(phase))
            return None
        if mode == 'channel-reverse':
            K = mixers[0].rho_raw.shape[0]
            order = torch.arange(K - 1, -1, -1)
            for m in mixers:
                for t in (m.rho_raw, m.theta, m.c_cos, m.c_sin):
                    t.copy_(t[order].clone())
            return order.tolist()
        if mode == 's4d-lin':
            for m in mixers:
                K, r = m.rho_raw.shape
                amp0 = torch.sqrt(m.c_cos ** 2 + m.c_sin ** 2).median()
                step = torch.logspace(-3, -1, K).view(K, 1)
                idx = torch.arange(1, r + 1, dtype=torch.float32).view(1, r)
                theta = math.pi * idx * step
                rho = torch.exp(-0.5 * step).expand(K, r)
                phase = torch.rand(K, r, generator=g) * 2.0 * math.pi
                m.rho_raw.copy_(torch.log(torch.expm1(-torch.log(rho))))
                m.theta.copy_(theta)
                m.c_cos.copy_(amp0 * torch.cos(phase))
                m.c_sin.copy_(amp0 * torch.sin(phase))
            return None
    raise ValueError(f'unknown --spectral-init {mode}')

def apply_rho_init(model, rho: float):
    rho = float(min(max(rho, 0.0001), 1 - 0.0001))
    n = 0
    with torch.no_grad():
        for blk in model.blocks:
            m = getattr(blk, 'mixer', None)
            if m is None or not hasattr(m, 'rho_raw'):
                continue
            m.rho_raw.fill_(math.log(math.expm1(-math.log(rho))))
            n += m.rho_raw.numel()
    return n
BUDGET_KS = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32]
VAL_KS = [2, 4, 8, 16, 32]

def mmap_microbatch(stream, idx, bs, L, device):
    start = idx * bs * L
    stop = start + bs * L + 1
    if stop > stream.size:
        if globals().get('_DATA_WRAP'):
            step_span = bs * L
            usable = (stream.size - 1) // step_span
            idx = idx % usable
            start = idx * step_span
            stop = start + step_span + 1
        else:
            raise RuntimeError(f'mmap exhausted at [{start}:{stop}] of {stream.size}')
    flat = torch.from_numpy(np.asarray(stream[start:stop], dtype=np.int64))
    if flat.max().item() == 0:
        raise RuntimeError(f'data region [{start}:{stop}] is all zeros (unstaged sparse file?)')
    blocks = flat.unfold(0, L + 1, L)
    x = blocks[:, :-1].contiguous().to(device, non_blocking=True)
    y = blocks[:, 1:].contiguous().to(device, non_blocking=True)
    return (x, y)

def chunked_ce_loss(h, y, W, chunk):
    hf = h.reshape(-1, h.shape[-1])
    yf = y.reshape(-1)
    n = hf.shape[0]
    tot = hf.new_zeros((), dtype=torch.float32)

    def f(hc, yc):
        lg = F.linear(hc, W)
        return F.nll_loss(F.log_softmax(lg, dim=-1, dtype=torch.float32), yc, reduction='sum')
    for i in range(0, n, chunk):
        tot = tot + checkpoint(f, hf[i:i + chunk], yf[i:i + chunk], use_reentrant=False)
    return tot / n

@torch.no_grad()
def _ns5(G, steps=5, eps=1e-07):
    a, b, c = (3.4445, -4.775, 2.0315)
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if tall:
        X = X.mT
    return X.to(G.dtype)

class MuonAdamW(torch.optim.Optimizer):

    def __init__(self, groups):
        super().__init__(groups, dict(lr=0.0))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            if g.get('use_muon'):
                mom, lr, wd = (g['momentum'], g['lr'], g['weight_decay'])
                for p in g['params']:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if 'buf' not in st:
                        st['buf'] = torch.zeros_like(p)
                    buf = st['buf']
                    buf.mul_(mom).add_(p.grad)
                    upd = _ns5(p.grad.add(buf, alpha=mom))
                    p.mul_(1 - lr * wd)
                    p.add_(upd, alpha=-lr * max(1.0, p.size(-2) / p.size(-1)) ** 0.5)
            else:
                lr, wd = (g['lr'], g['weight_decay'])
                b1, b2, eps = (0.9, 0.95, 1e-08)
                for p in g['params']:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if 'm' not in st:
                        st['m'] = torch.zeros_like(p)
                        st['v'] = torch.zeros_like(p)
                        st['t'] = 0
                    st['t'] += 1
                    m, v, t = (st['m'], st['v'], st['t'])
                    m.mul_(b1).add_(p.grad, alpha=1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    p.mul_(1 - lr * wd)
                    denom = (v / (1 - b2 ** t)).sqrt().add_(eps)
                    p.addcdiv_(m / (1 - b1 ** t), denom, value=-lr)

def build_optimizer(model, lr, weight_decay, no_wd_kernel=False, muon=False, muon_lr=0.02):
    decay, no_decay = ([], [])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or 'adapters.' in name or any((t in name.lower() for t in ('bias', 'norm', 'emb', 'head'))) or (no_wd_kernel and any((t in name for t in ('rho_raw', '.theta', 'c_cos', 'c_sin')))):
            no_decay.append(p)
        else:
            decay.append(p)
    if muon:
        kern = ('rho_raw', '.theta', 'c_cos', 'c_sin')
        kern_ids = {id(p) for n, p in model.named_parameters() if any((t in n for t in kern))}
        muon_ps = [p for p in decay if id(p) not in kern_ids]
        adam_dec = [p for p in decay if id(p) in kern_ids]
        return MuonAdamW([dict(params=muon_ps, use_muon=True, lr=muon_lr, base_lr=muon_lr, momentum=0.95, weight_decay=weight_decay * lr / muon_lr), dict(params=adam_dec, use_muon=False, lr=lr, base_lr=lr, weight_decay=weight_decay), dict(params=no_decay, use_muon=False, lr=lr, base_lr=lr, weight_decay=0.0)])
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.95), eps=1e-08, fused=True)
    for g in opt.param_groups:
        g['base_lr'] = lr
    return opt

def lr_mult(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

def gap_weights_from_val(val, ks, k_max):
    anchors = sorted(((int(k[1:]), v) for k, v in val.items() if k.startswith('K') and int(k[1:]) < k_max))
    full = val.get(f'K{k_max}')
    if not anchors or full is None:
        return None
    xs = [math.log2(k) for k, _ in anchors]
    ys = [max(0.0, v - full) for _, v in anchors]
    ws = []
    for k in ks:
        x = math.log2(k)
        if x <= xs[0]:
            w = ys[0]
        elif x >= xs[-1]:
            w = ys[-1]
        else:
            for i in range(len(xs) - 1):
                if xs[i] <= x <= xs[i + 1]:
                    t = (x - xs[i]) / (xs[i + 1] - xs[i])
                    w = ys[i] + t * (ys[i + 1] - ys[i])
                    break
        ws.append(max(0.0, w))
    tot = sum(ws)
    return [w / tot for w in ws] if tot > 0 else None

def weighted_choice(rng, ks, ws):
    u = rng.random()
    acc = 0.0
    for k, w in zip(ks, ws):
        acc += w
        if u < acc:
            return k
    return ks[-1]

def weighted_choice_subset(rng, ks, ws, allowed):
    pairs = [(k, w) for k, w in zip(ks, ws) if k in allowed]
    tot = sum((w for _, w in pairs))
    if not pairs or tot <= 0:
        return None
    return weighted_choice(rng, [k for k, _ in pairs], [w / tot for _, w in pairs])

def parse_curriculum(spec):
    groups = []
    for part in spec.replace('/', ';').split(';'):
        part = part.strip()
        if not part:
            continue
        frac, ks = part.split(':')
        groups.append((float(frac), {int(k) for k in ks.split(',') if k.strip()}))
    groups.sort(key=lambda g: g[0])
    assert groups, '--budget-curriculum: empty spec'
    return groups

def curriculum_active(step, total_steps, groups):
    frac = step / max(1, total_steps)
    act = set()
    for f, ks in groups:
        if frac >= f:
            act |= ks
    return act

def interp_log2(anchor_ks, anchor_ws, ks):
    xs = [math.log2(k) for k in anchor_ks]
    out = []
    for k in ks:
        x = math.log2(k)
        if x <= xs[0]:
            w = anchor_ws[0]
        elif x >= xs[-1]:
            w = anchor_ws[-1]
        else:
            w = anchor_ws[-1]
            for i in range(len(xs) - 1):
                if xs[i] <= x <= xs[i + 1]:
                    t = (x - xs[i]) / (xs[i + 1] - xs[i])
                    w = anchor_ws[i] + t * (anchor_ws[i + 1] - anchor_ws[i])
                    break
        out.append(w)
    return out

def dwa_update(val, hist, ks, k_max, f0, temp, f_min, f_max, f_prev=None, rate=0.05, floor=0.5):
    tasks = {f'K{k_max}': val.get(f'K{k_max}')}
    for k in sorted((int(key[1:]) for key in val if key.startswith('K') and int(key[1:]) < k_max)):
        tasks[f'K{k}'] = val[f'K{k}']
    if any((v is None for v in tasks.values())) or len(tasks) < 2:
        return (None, None, hist)
    for name, v in tasks.items():
        hist.setdefault(name, []).append(float(v))
    if any((len(hist[name]) < 2 for name in tasks)):
        return (None, None, hist)
    d = {name: hist[name][-2] - hist[name][-1] for name in tasks}
    d_mean = sum(d.values()) / len(d)
    scale = max(1e-06, temp * sum((abs(x) for x in d.values())) / len(d))
    w = {name: math.exp(max(-20.0, min(20.0, -(d[name] - d_mean) / scale))) for name in tasks}
    w_full = w[f'K{k_max}']
    narrow_names = [n for n in tasks if n != f'K{k_max}']
    w_narrow_mean = sum((w[n] for n in narrow_names)) / len(narrow_names)
    f = f0 * w_full / (f0 * w_full + (1.0 - f0) * w_narrow_mean)
    f = min(f_max, max(f_min, f))
    if f_prev is not None and rate > 0:
        f = min(f_prev + rate, max(f_prev - rate, f))
    anchor_ks = [int(n[1:]) for n in narrow_names]
    anchor_ws = [w[n] for n in narrow_names]
    ws = interp_log2(anchor_ks, anchor_ws, ks)
    tot = sum(ws)
    ws = [x / tot for x in ws] if tot > 0 else [1.0 / len(ks)] * len(ks)
    ws = [(1.0 - floor) * x + floor / len(ks) for x in ws]
    return (f, ws, hist)

def sample_budget(step, rng, *, warmup_steps, full_every, ks, k_max, tiny_below=0, tiny_prob=0.0):
    if step < warmup_steps or (full_every and step % full_every == 0):
        return k_max
    ks = [k for k in ks if k <= k_max]
    if not ks:
        return k_max
    if tiny_below:
        tiny = [k for k in ks if k < tiny_below]
        big = [k for k in ks if k >= tiny_below]
        if tiny and rng.random() >= tiny_prob:
            return rng.choice(big)
        if tiny:
            return rng.choice(tiny)
    return rng.choice(ks)

@torch.inference_mode()
def _resolve_val_ks(args):
    if getattr(args, 'val_ks', ''):
        return [int(v) for v in args.val_ks.split(',') if v.strip()]
    return VAL_KS

@torch.no_grad()
def validate(model, val_stream, args, device):
    model.eval()
    out = {}
    for K in sorted(set([k for k in _resolve_val_ks(args) if k <= args.k_max] + [args.k_max])):
        tot, n = (0.0, 0)
        for b in range(args.val_batches):
            x, y = mmap_microbatch(val_stream, b, args.val_batch_size, args.seq_len, device)
            cap = K / args.k_max if args.prior_elastic else K
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, capacity=cap)
            tot += F.cross_entropy(logits.float().view(-1, MODEL_VOCAB), y.view(-1), reduction='sum').item()
            n += y.numel()
        out[f'K{K}'] = tot / n
    model.train()
    return out

@torch.no_grad()
def validate_masks(model, val_stream, args, device, masks):
    model.eval()
    out = {}
    for mk in masks:
        set_posthoc_mask(model, mk)
        cap = int(mk.get('capacity') or args.k_max)
        tot, n = (0.0, 0)
        for b in range(args.val_batches):
            x, y = mmap_microbatch(val_stream, b, args.val_batch_size, args.seq_len, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, capacity=cap)
            tot += F.cross_entropy(logits.float().view(-1, MODEL_VOCAB), y.view(-1), reduction='sum').item()
            n += y.numel()
        out[mk['name']] = tot / n
    set_posthoc_mask(model, None)
    model.train()
    return out

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--data-dir', default=os.environ.get('ESSH_DATA_GPT2', 'data/fineweb_edu_gpt2_5b'))
    p.add_argument('--out', required=True)
    p.add_argument('--fits', default=os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'), 'hankel_fits_permode_L2048_K32_r8.json'))
    p.add_argument('--d-model', type=int, default=768)
    p.add_argument('--n-layers', type=int, default=12)
    p.add_argument('--d-ff', type=int, default=2048)
    p.add_argument('--k-max', type=int, default=32)
    p.add_argument('--swa-kv-heads', type=int, default=0)
    p.add_argument('--mamba-elastic', action='store_true')
    p.add_argument('--mamba-nested', action='store_true')
    p.add_argument('--mamba-no-ffn', action='store_true')
    p.add_argument('--mamba-headdim', type=int, default=64)
    p.add_argument('--r-modes', type=int, default=8)
    p.add_argument('--head-dim', type=int, default=None)
    p.add_argument('--no-zgate', action='store_true')
    p.add_argument('--no-conv', action='store_true')
    p.add_argument('--bc-norm', action='store_true')
    p.add_argument('--bc-norm-skip', type=int, default=0)
    p.add_argument('--mixer-fixed', action='store_true')
    p.add_argument('--full-microbatches', type=int, default=0)
    p.add_argument('--full-ramp-start', type=float, default=0.0)
    p.add_argument('--full-ramp-end', type=float, default=1.0)
    p.add_argument('--budget-gap-sampling', action='store_true')
    p.add_argument('--budget-ks', default='')
    p.add_argument('--budget-curriculum', default='')
    p.add_argument('--full-adaptive', default='', choices=['', 'dwa'])
    p.add_argument('--full-adaptive-min', type=float, default=0.5)
    p.add_argument('--full-adaptive-max', type=float, default=0.9)
    p.add_argument('--full-adaptive-temp', type=float, default=0.5)
    p.add_argument('--full-adaptive-rate', type=float, default=0.05)
    p.add_argument('--full-adaptive-floor', type=float, default=0.5)
    p.add_argument('--bc-norm-blend', action='store_true')
    p.add_argument('--trap', choices=['none', 'mode', 'token'], default='none')
    p.add_argument('--backend', choices=['replicated', 'ms_ssd'], default='replicated')
    p.add_argument('--phase-selective', action='store_true')
    p.add_argument('--phase-offset', action='store_true')
    p.add_argument('--elastic-after', type=float, default=0.0)
    p.add_argument('--swa-window-list', default='')
    p.add_argument('--dim-write-gate', action='store_true')
    p.add_argument('--mimo-readout', action='store_true')
    p.add_argument('--gate-conv', action='store_true')
    p.add_argument('--narrow-distill-only', action='store_true')
    p.add_argument('--feat-distill', type=float, default=0.0)
    p.add_argument('--fixed-k', type=int, default=0)
    p.add_argument('--self-similar', action='store_true')
    p.add_argument('--width-exp', type=float, default=0.0)
    p.add_argument('--vocab-rank-exp', type=float, default=0.0)
    p.add_argument('--ffn-tier-scale', action='store_true')
    p.add_argument('--ffn-sort-every', type=int, default=0)
    p.add_argument('--ffn-sort-until', type=float, default=0.8)
    p.add_argument('--slice-grad-scale', type=float, default=1.0)
    p.add_argument('--mixer-slice-grad-scale', type=float, default=1.0)
    p.add_argument('--mixer-frac-exp', type=float, default=1.0)
    p.add_argument('--compile-blocks', action='store_true')
    p.add_argument('--chunked-ce', action='store_true')
    p.add_argument('--ce-chunk', type=int, default=4096)
    p.add_argument('--act-checkpoint', type=int, default=0)
    p.add_argument('--act-checkpoint-mode', default='outside', choices=['outside', 'inside'])
    p.add_argument('--compile-model', action='store_true')
    p.add_argument('--compile-autotune', action='store_true')
    p.add_argument('--ddp-reduce-chunk-mb', type=int, default=0)
    p.add_argument('--ddp-overlap', action='store_true')
    p.add_argument('--ddp-bucket-mb', type=int, default=25)
    p.add_argument('--rank-mix-period', type=int, default=0)
    p.add_argument('--budget-shared-rng', action='store_true')
    p.add_argument('--budget-per-microbatch', action='store_true')
    p.add_argument('--tier-adapter-rank', type=int, default=0)
    p.add_argument('--clean-shared', action='store_true')
    p.add_argument('--data-wrap', action='store_true')
    p.add_argument('--muon', action='store_true')
    p.add_argument('--muon-lr', type=float, default=0.02)
    p.add_argument('--ema', type=float, default=0.0)
    p.add_argument('--tiny-below', type=int, default=0)
    p.add_argument('--tiny-prob', type=float, default=0.0)
    p.add_argument('--ffn-floor-k', type=int, default=0)
    p.add_argument('--tie-emb', action='store_true')
    p.add_argument('--no-wd-kernel', action='store_true')
    p.add_argument('--per-mode-clock', action='store_true')
    p.add_argument('--zoh-phase', action='store_true')
    p.add_argument('--gated-norm', action='store_true')
    p.add_argument('--elastic-ffn', action='store_true')
    p.add_argument('--ffn-frac-exp', type=float, default=1.0)
    p.add_argument('--distill-obj', default='kl', choices=['kl', 'tv'])
    p.add_argument('--narrow-ce-scale', type=float, default=1.0)
    p.add_argument('--self-distill', type=float, default=0.0)
    p.add_argument('--per-mode-gates', action='store_true')
    p.add_argument('--neutral-gates', action='store_true')
    p.add_argument('--no-selective-clock', action='store_true')
    p.add_argument('--random-init', action='store_true')
    p.add_argument('--spectral-init', default='fits', choices=['fits', 'channel-shuffle', 'random-modes', 'channel-reverse', 's4d-lin'])
    p.add_argument('--spectral-init-seed', type=int, default=0)
    p.add_argument('--rho-init', type=float, default=0.0)
    p.add_argument('--budget-2d', action='store_true')
    p.add_argument('--budget-2d-mix', default='')
    p.add_argument('--no-budget', action='store_true')
    p.add_argument('--mamba-version', type=int, default=2, choices=[2, 3])
    p.add_argument('--prior-elastic', default='', choices=['', 'matmamba', 'matformer'])
    p.add_argument('--prior-repo', default=os.environ.get('ESSH_EXTERNAL_REPO', ''))
    p.add_argument('--mamba-baseline', action='store_true')
    p.add_argument('--gdn-baseline', action='store_true')
    p.add_argument('--gdn-heads', type=int, default=0)
    p.add_argument('--gdn-head-dim', type=int, default=256)
    p.add_argument('--gdn-expand-v', type=float, default=2.0)
    p.add_argument('--gramian-sort-every', type=int, default=0)
    p.add_argument('--gsbd-beta', type=float, default=0.8)
    p.add_argument('--gsbd-deadband', type=float, default=0.15)
    p.add_argument('--gsbd-freeze-frac', type=float, default=0.4)
    p.add_argument('--shuffle-channels-init', action='store_true')
    p.add_argument('--probe-batches', type=int, default=2)
    p.add_argument('--swa-layers', default='')
    p.add_argument('--swa-window', type=int, default=512)
    p.add_argument('--seq-len', type=int, default=2048)
    p.add_argument('--val-ks', default='')
    p.add_argument('--init-ckpt', default='')
    p.add_argument('--teacher-ckpt', default='')
    p.add_argument('--teacher-kl', type=float, default=1.0)
    p.add_argument('--mask-set', default='')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--target-tokens', type=int, default=1000000000)
    p.add_argument('--schedule-steps', type=int, default=0)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--warmup-ratio', type=float, default=0.01)
    p.add_argument('--min-lr-ratio', type=float, default=0.1)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--budget-warmup-tokens', type=int, default=250000000)
    p.add_argument('--budget-full-every', type=int, default=8)
    p.add_argument('--budget-k-min', type=int, default=2)
    p.add_argument('--checkpoint-every-steps', type=int, default=500)
    p.add_argument('--validate-every-steps', type=int, default=500)
    p.add_argument('--val-batches', type=int, default=16)
    p.add_argument('--val-batch-size', type=int, default=8)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--seed', type=int, default=197)
    args = p.parse_args()
    if args.budget_ks:
        _ks = sorted({int(v) for v in args.budget_ks.split(',') if v.strip()})
        assert _ks and min(_ks) >= 1, '--budget-ks needs positive capacities'
        BUDGET_KS[:] = _ks
    if args.full_adaptive and args.full_ramp_start > 0:
        raise SystemExit('--full-adaptive and --full-ramp-start are exclusive')
    if args.mamba_baseline and (not (args.mamba_elastic or args.mamba_nested)):
        args.no_budget = True
    if args.gdn_baseline:
        args.no_budget = True
        args.random_init = True
    if args.mask_set:
        args.no_budget = True
        if args.self_distill > 0:
            p.error('--mask-set: the frozen teacher (--teacher-ckpt) replaces --self-distill')
    if args.narrow_ce_scale != 1.0 and (args.self_distill > 0 or args.teacher_ckpt):
        p.error('--narrow-ce-scale is the no-teacher control; use it with --self-distill 0')
    if args.teacher_ckpt and args.chunked_ce:
        p.error('--teacher-ckpt distils on the full-logits path; drop --chunked-ce')
    if args.chunked_ce:
        _bad = [f for f, on in [('--feat-distill', args.feat_distill > 0), ('--prior-elastic', bool(args.prior_elastic)), ('--vocab-rank-exp', args.vocab_rank_exp > 0), ('--width-exp', args.width_exp > 0), ('--self-similar', args.self_similar)] if on]
        if _bad:
            p.error('--chunked-ce needs the plain full-logits head path; remove ' + ', '.join(_bad))
    if args.compile_model and args.prior_elastic:
        p.error('--compile-model compiles the V2LM residual stack (capacity = integer budget); --prior-elastic builds a different module with a ratio capacity')
    if args.compile_model and args.feat_distill > 0:
        p.error('--compile-model bypasses the per-block forward hooks that --feat-distill registers on model.blocks')
    if args.compile_autotune and (not (args.compile_blocks or args.compile_model)):
        p.error('--compile-autotune only changes how torch.compile lowers graphs; pass --compile-blocks and/or --compile-model')
    if args.ddp_bucket_mb <= 0:
        p.error('--ddp-bucket-mb must be positive')
    if args.act_checkpoint:
        _bad = [f for f, on in [('--feat-distill', args.feat_distill > 0), ('--prior-elastic', bool(args.prior_elastic)), ('--compile-model', bool(getattr(args, 'compile_model', False)))] if on]
        if _bad:
            p.error('--act-checkpoint cannot be combined with ' + ', '.join(_bad))
    rank, world, device = dist_env()
    if world > 1:
        assert args.grad_accum % world == 0, 'grad_accum must be divisible by world size'
    accum_eff = args.grad_accum // world
    if args.budget_2d and (not (args.budget_per_microbatch and (not args.rank_mix_period) and (not args.no_budget))):
        raise SystemExit('--budget-2d needs --budget-per-microbatch and no rank mixing / --no-budget')
    budget_2d_mix = parse_budget_2d_mix(args.budget_2d_mix) if args.budget_2d else (0.0, 0.0)
    if args.budget_per_microbatch and args.full_microbatches:
        if args.full_microbatches >= accum_eff:
            raise SystemExit(f'--full-microbatches {args.full_microbatches} >= per-rank microbatches {accum_eff} (world={world}, grad_accum={args.grad_accum}): every microbatch would run at K=k_max.')
        if rank == 0:
            print(f'[budget] per-rank microbatches={accum_eff} full={args.full_microbatches} full_share={args.full_microbatches / accum_eff:.2f}', flush=True)
    if args.rank_mix_period:
        from mix_protocol import check_config as _mix_check
        _mix_check(world, args.rank_mix_period, args.full_microbatches, args.budget_per_microbatch, args.budget_shared_rng, args.ddp_overlap)
        if rank == 0:
            print(f'[budget] rank-level mixing: period={args.rank_mix_period} full ranks/step={world - world // args.rank_mix_period} of {world}, per-rank microbatches={accum_eff}', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / 'log.jsonl'
    manifest = json.loads((Path(args.data_dir) / 'manifest.json').read_text())
    global MODEL_VOCAB
    MODEL_VOCAB = int(manifest['model_vocab'])
    tok_dtype = np.uint32 if 'uint32' in manifest.get('dtype', 'uint16') else np.uint16
    train_stream = np.memmap(Path(args.data_dir) / manifest['train_file'], dtype=tok_dtype, mode='r')
    val_stream = np.memmap(Path(args.data_dir) / manifest['val_file'], dtype=tok_dtype, mode='r')
    if args.data_wrap:
        globals()['_DATA_WRAP'] = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cfg = dict(vocab_size=MODEL_VOCAB, d_model=args.d_model, n_layers=args.n_layers, d_ff=args.d_ff, k_max=args.k_max, r_modes=args.r_modes, head_dim=args.head_dim, use_zgate=not args.no_zgate, use_conv=not args.no_conv, backend=args.backend, mamba_version=args.mamba_version, per_mode_gates=args.per_mode_gates, tie_emb=args.tie_emb, ffn_floor_k=args.ffn_floor_k, per_mode_clock=args.per_mode_clock, zoh_phase=args.zoh_phase, dim_write_gate=args.dim_write_gate, mimo_readout=args.mimo_readout, gate_conv=args.gate_conv, phase_selective=args.phase_selective, phase_offset=args.phase_offset, gated_norm=args.gated_norm, bc_norm=args.bc_norm, bc_norm_skip=args.bc_norm_skip, bc_norm_blend=args.bc_norm_blend, trap=args.trap, mixer_fixed=args.mixer_fixed, mixer_frac_exp=args.mixer_frac_exp, elastic_ffn=args.elastic_ffn, tier_adapter_rank=args.tier_adapter_rank, ffn_tier_scale=args.ffn_tier_scale, vocab_rank_exp=args.vocab_rank_exp, width_exp=args.width_exp, self_similar=args.self_similar, slice_grad_scale=args.slice_grad_scale, mixer_slice_grad_scale=args.mixer_slice_grad_scale, clean_shared=args.clean_shared, ffn_frac_exp=args.ffn_frac_exp, swa_layers=[int(i) for i in args.swa_layers.split(',') if i], swa_window=args.swa_window, swa_kv_heads=args.swa_kv_heads, mamba_elastic=args.mamba_elastic, mamba_nested=args.mamba_nested, mamba_no_ffn=args.mamba_no_ffn, mamba_headdim=args.mamba_headdim, swa_windows=dict(zip([int(x) for x in args.swa_layers.split(',') if x.strip()], [int(x) for x in args.swa_window_list.split(',')])) if args.swa_window_list else None, mamba_baseline=args.mamba_baseline, gdn_baseline=args.gdn_baseline, gdn_heads=args.gdn_heads, gdn_head_dim=args.gdn_head_dim, gdn_expand_v=args.gdn_expand_v)
    if args.prior_elastic:
        sys.path.insert(0, args.prior_repo)
        mod = __import__(f'models.{args.prior_elastic}', fromlist=['build_model'])
        model = mod.build_model(dict(cfg, seed=args.seed, dropout=0.0, stoch_depth=0.0, seq_len=args.seq_len, n_heads=max(1, args.d_model // 64), matformer_d_ff=args.d_ff))
        if model.head.weight is model.emb.weight:
            head = torch.nn.Linear(args.d_model, MODEL_VOCAB, bias=False)
            torch.nn.init.normal_(head.weight, mean=0.0, std=0.02)
            model.head = head
        model.emb.padding_idx = None
    else:
        model = V2LM(cfg)
    if not args.random_init and (not args.mamba_baseline) and (not args.prior_elastic):
        model.init_from_fits(args.fits)
        if args.rho_init > 0:
            n_set = apply_rho_init(model, args.rho_init)
            print(f"[rho-init] every mode's decay factor set to {args.rho_init} ({n_set} modes)", flush=True)
        if args.spectral_init != 'fits':
            perm = apply_spectral_init_variant(model, args.spectral_init, args.spectral_init_seed)
            print(f'[spectral-init] {args.spectral_init} seed {args.spectral_init_seed}' + (f' channel permutation {perm}' if perm is not None else ''), flush=True)
    if args.init_ckpt:
        _blob = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        _missing, _unexpected = model.load_state_dict(_blob['model'], strict=False)
        _real = [k for k in _missing if not k.endswith('act_sq')]
        if _real or _unexpected:
            raise RuntimeError(f'ckpt mismatch: missing={_real} unexpected={_unexpected}')
        print(f'initialized weights from {args.init_ckpt}', flush=True)
    if args.neutral_gates or args.no_selective_clock:
        for blk in model.blocks:
            if not hasattr(blk, 'mixer'):
                continue
            frozen = []
            if args.neutral_gates:
                frozen += [blk.mixer.write_gate.weight, blk.mixer.write_gate.bias, blk.mixer.read_gate.weight, blk.mixer.read_gate.bias]
            if args.no_selective_clock:
                frozen += [blk.mixer.dt_proj.weight]
            for t in frozen:
                t.requires_grad_(False)
                t.data.zero_()
    if args.shuffle_channels_init:
        shuffle_rng = torch.Generator().manual_seed(args.seed + 7)
        for blk in model.blocks:
            if not hasattr(blk, 'mixer'):
                continue
            perm = torch.randperm(args.k_max, generator=shuffle_rng)
            gsbd.permute_layer_channels(blk.mixer, perm)
    model.to(device)
    n_params = sum((p.numel() for p in model.parameters()))
    print(f'[arm={args.arm}] params={n_params:,}', flush=True)
    teacher_model = None
    if args.teacher_ckpt:
        _tb = torch.load(args.teacher_ckpt, map_location='cpu', weights_only=False)
        teacher_model = V2LM(_tb['cfg'])
        _tm, _tu = teacher_model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in _tb['model'].items()}, strict=False)
        _treal = [k for k in _tm if not k.endswith('act_sq')]
        if _treal or _tu:
            raise RuntimeError(f'teacher ckpt mismatch: missing={_treal} unexpected={_tu}')
        teacher_model = teacher_model.to(device).eval()
        for _q in teacher_model.parameters():
            _q.requires_grad_(False)
        print(f'[teacher] frozen {args.teacher_ckpt} params={sum((q.numel() for q in teacher_model.parameters())):,} kl_weight={args.teacher_kl}', flush=True)
    masks = None
    if args.mask_set:
        masks = json.loads(Path(args.mask_set).read_text())['masks']
        print(f'[mask-set] {len(masks)} masks (uniform per micro-batch): ' + ', '.join((f"{m['name']}={m.get('params', '?')}" for m in masks)), flush=True)
    probe = [mmap_microbatch(val_stream, 64 + i, args.val_batch_size, args.seq_len, device)[0].cpu() for i in range(args.probe_batches)]
    opt = build_optimizer(model, args.lr, args.weight_decay, args.no_wd_kernel, muon=args.muon, muon_lr=args.muon_lr)
    if args.ffn_sort_every and getattr(model, 'vocab', None) is not None:
        model.vocab.track_importance = True
    if args.ffn_sort_every:
        for _b in model.blocks:
            _f = getattr(_b, 'ffn', None)
            if _f is not None and hasattr(_f, 'track_importance'):
                _f.track_importance = True
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = args.target_tokens // tokens_per_step
    sched_steps = args.schedule_steps if args.schedule_steps > 0 else total_steps
    warmup_steps = max(1, int(sched_steps * args.warmup_ratio))
    if rank == 0 and args.schedule_steps > 0:
        print(f'[schedule] cosine length {sched_steps} steps, training to {total_steps}; lr is constant at min after step {sched_steps}', flush=True)
    budget_warmup_steps = args.budget_warmup_tokens // tokens_per_step
    budget_rng = random.Random(args.seed + 1)
    budget_rng2 = random.Random(args.seed + 7919)
    budget_rank_seed = world > 1 and args.budget_per_microbatch and (not args.budget_shared_rng)
    start_step = 0
    _dwa_hist_ck = {}
    gsbd_ema = None
    latest = out / 'latest.pt'
    if latest.is_file():
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start_step = ck['step']
        budget_rng.setstate(ck['budget_rng'])
        if 'budget_rng2' in ck:
            budget_rng2.setstate(ck['budget_rng2'])
        if ck.get('gsbd_ema') is not None:
            gsbd_ema = ck['gsbd_ema'].to(device)
        _dwa_hist_ck = ck.get('dwa_hist') or {}
        print(f'resumed at step {start_step}', flush=True)
    if args.compile_autotune:
        enable_inductor_autotune(rank == 0)
    if args.compile_blocks and (not (args.act_checkpoint and args.act_checkpoint_mode == 'inside')):
        compile_blocks(model)
        print('blocks wrapped in torch.compile (static shapes)', flush=True)
        if teacher_model is not None:
            compile_blocks(teacher_model)
    if args.act_checkpoint:
        apply_act_checkpoint(model, args.act_checkpoint, mode=args.act_checkpoint_mode, compiled=bool(args.compile_blocks), verbose=rank == 0)
    act_sq_guard = ActSqGuard(model if args.act_checkpoint else None)
    if args.compile_model:
        if not args.compile_blocks:
            compile_blocks(model)
        compile_model_stack(model, verbose=rank == 0)
    reducer = None
    if args.ddp_overlap and world > 1:
        reducer = GradBucketReducer(model, args.ddp_bucket_mb, verbose=rank == 0)
    with open(log_path, 'a') as lg:
        lg.write(json.dumps({'event': 'start', 'arm': args.arm, 'params': n_params, 'total_steps': total_steps, 'cfg': cfg, 'argv': vars(args)}) + '\n')
    model.train()
    t0 = time.perf_counter()
    gap_ks = [k for k in BUDGET_KS if k >= args.budget_k_min and k < args.k_max]
    gap_w = None
    cur_groups = parse_curriculum(args.budget_curriculum) if args.budget_curriculum else None

    def _sample_ks(step):
        ks = [k for k in BUDGET_KS if k >= args.budget_k_min]
        if cur_groups is not None:
            act = curriculum_active(step, total_steps, cur_groups)
            ks = [k for k in ks if k in act]
        return ks
    adapt_f = None
    adapt_w = None
    dwa_hist = dict(_dwa_hist_ck)
    for step in range(start_step, total_steps):
        _rl_t_step = time.perf_counter()
        _rl_ks = []
        _rl_fs = []
        _rl_masks = []
        if budget_rank_seed:
            budget_rng = random.Random((args.seed + 1) * 1000003 + rank * 7919 + step)
            budget_rng2 = random.Random((args.seed + 1) * 1000003 + rank * 7919 + step + 500009)
        elastic_on = args.elastic_after <= 0.0 or step >= int(args.elastic_after * total_steps)
        if args.fixed_k:
            K = args.fixed_k
        else:
            K = args.k_max if args.no_budget or not elastic_on else sample_budget(step, budget_rng, warmup_steps=budget_warmup_steps, full_every=args.budget_full_every, ks=_sample_ks(step), k_max=args.k_max, tiny_below=args.tiny_below, tiny_prob=args.tiny_prob)
        mult = lr_mult(step, warmup_steps, sched_steps, args.min_lr_ratio)
        for g in opt.param_groups:
            g['lr'] = g.get('base_lr', args.lr) * mult
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        loss_acc_t = torch.zeros((), device=device)
        _lp_full = torch.zeros((), device=device)
        _lp_narrow = torch.zeros((), device=device)
        _n_full_mb = 0
        _n_narrow_mb = 0
        permb_active = args.budget_per_microbatch and elastic_on and (not args.fixed_k) and (not args.no_budget)
        n_full = args.full_microbatches if args.full_microbatches else (accum_eff + 1) // 2
        if args.full_ramp_start > 0:
            _ramp_t0 = int(args.full_ramp_start * total_steps)
            if step >= _ramp_t0:
                frac = min(1.0, (step - _ramp_t0) / max(1, total_steps - 1 - _ramp_t0))
                f0 = n_full / accum_eff
                f_t = f0 + (args.full_ramp_end - f0) * frac
                n_full = min(accum_eff, int(round(f_t * accum_eff)))
        if args.full_adaptive and adapt_f is not None:
            n_full = min(accum_eff - 1, max(1, int(round(adapt_f * accum_eff))))
        for micro in range(accum_eff):
            if reducer is not None and micro == accum_eff - 1:
                reducer.arm()
            x, y = mmap_microbatch(train_stream, step * args.grad_accum + micro * world + rank, args.batch_size, args.seq_len, device)
            K_mb = K
            F_mb = None
            if permb_active and args.rank_mix_period:
                from mix_protocol import rank_is_narrow as _rank_is_narrow
                if _rank_is_narrow(rank, step, args.rank_mix_period):
                    K_mb = sample_budget(step, budget_rng, warmup_steps=budget_warmup_steps, full_every=0, ks=_sample_ks(step), k_max=args.k_max, tiny_below=args.tiny_below, tiny_prob=args.tiny_prob)
                else:
                    K_mb = args.k_max
            elif permb_active:
                if micro < n_full:
                    K_mb = args.k_max
                elif args.budget_gap_sampling and gap_w is not None:
                    K_mb = weighted_choice(budget_rng, gap_ks, gap_w)
                elif args.full_adaptive and adapt_w is not None and any((k in set(_sample_ks(step)) for k in gap_ks)):
                    K_mb = weighted_choice_subset(budget_rng, gap_ks, adapt_w, set(_sample_ks(step)))
                else:
                    K_mb = sample_budget(step, budget_rng, warmup_steps=budget_warmup_steps, full_every=0, ks=_sample_ks(step), k_max=args.k_max, tiny_below=args.tiny_below, tiny_prob=args.tiny_prob)
            if args.budget_2d and permb_active and (not args.rank_mix_period):
                if micro < n_full:
                    F_mb = args.k_max
                else:
                    F_mb = sample_budget(step, budget_rng2, warmup_steps=budget_warmup_steps, full_every=0, ks=_sample_ks(step), k_max=args.k_max, tiny_below=args.tiny_below, tiny_prob=args.tiny_prob)
                    u = budget_rng2.random()
                    if u < budget_2d_mix[0]:
                        F_mb = K_mb
                    elif u < budget_2d_mix[0] + budget_2d_mix[1]:
                        K_mb = args.k_max
            mask_mb = None
            if masks is not None:
                mask_mb = masks[random.Random((args.seed + 2) * 1000003 + step * 1031 + micro).randrange(len(masks))]
                set_posthoc_mask(model, mask_mb)
                K_mb = int(mask_mb.get('capacity') or args.k_max)
                _rl_masks.append(mask_mb['name'])
            _rl_ks.append(int(K_mb))
            _rl_fs.append(int(F_mb) if F_mb is not None else -1)
            teacher = None
            feats_t = None
            _narrow_mb = K_mb < args.k_max or (F_mb is not None and F_mb < args.k_max)
            if args.self_distill > 0 and _narrow_mb and (not args.chunked_ce):
                if args.feat_distill > 0:
                    feats_t = []
                    hs = [b.register_forward_hook(lambda m, i, o, _f=feats_t: _f.append(o.detach())) for b in model.blocks]
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    teacher = model(x, capacity=args.k_max).float()
                if args.feat_distill > 0:
                    for h in hs:
                        h.remove()
                    hs = []
            if teacher_model is not None:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    teacher = teacher_model(x, capacity=None).float()
            cap = K_mb / args.k_max if args.prior_elastic else K_mb
            feats_s = None
            if feats_t is not None:
                feats_s = []
                hs = [b.register_forward_hook(lambda m, i, o, _f=feats_s: _f.append(o)) for b in model.blocks]
            if args.chunked_ce:
                ht = None
                if args.self_distill > 0 and _narrow_mb:
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        ht = model(x, capacity=args.k_max, return_hidden=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    h = model(x, capacity=cap, return_hidden=True, ffn_capacity=F_mb)
                    if ht is not None:
                        loss = chunked_ce_distill_loss(h, y, model.head.weight, ht, args.ce_chunk, args.self_distill, args.distill_obj, args.narrow_distill_only)
                    else:
                        loss = chunked_ce_loss(h, y, model.head.weight, args.ce_chunk)
                        if _narrow_mb and args.narrow_ce_scale != 1.0:
                            loss = loss * args.narrow_ce_scale
                if _narrow_mb:
                    _lp_narrow += loss.detach()
                    _n_narrow_mb += 1
                else:
                    _lp_full += loss.detach()
                    _n_full_mb += 1
                with act_sq_guard:
                    (loss / args.grad_accum).backward()
                loss_acc_t += loss.detach() / args.grad_accum
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, capacity=cap, ffn_capacity=F_mb)
                lg = logits.view(-1, MODEL_VOCAB)
                loss = F.nll_loss(F.log_softmax(lg, dim=-1, dtype=torch.float32), y.view(-1))
                if teacher is None and _narrow_mb and (args.narrow_ce_scale != 1.0):
                    loss = loss * args.narrow_ce_scale
                if teacher is not None and args.narrow_distill_only:
                    loss = loss * 0.0
                if teacher is not None:
                    tl = teacher.view(-1, MODEL_VOCAB)
                    lsm = F.log_softmax(lg, dim=-1, dtype=torch.float32)
                    tsm = F.log_softmax(tl, dim=-1, dtype=torch.float32)
                    _dw, _obj = (args.self_distill, args.distill_obj)
                    if teacher_model is not None:
                        _dw, _obj = (args.teacher_kl, 'kl')
                    if _obj == 'tv':
                        div = 0.5 * (lsm.exp() - tsm.exp()).abs().sum(-1).mean()
                    else:
                        div = F.kl_div(lsm, tsm, log_target=True, reduction='batchmean')
                    loss = loss + _dw * div
                if feats_s is not None:
                    for h in hs:
                        h.remove()
                    fl = 0.0
                    for a_s, b_t in zip(feats_s, feats_t):
                        if a_s.shape != b_t.shape:
                            continue
                        fl = fl + (1.0 - F.cosine_similarity(a_s.float(), b_t.float(), dim=-1).mean())
                    loss = loss + args.feat_distill * fl / max(1, len(feats_s))
            if _narrow_mb:
                _lp_narrow += loss.detach()
                _n_narrow_mb += 1
            else:
                _lp_full += loss.detach()
                _n_full_mb += 1
            with act_sq_guard:
                (loss / args.grad_accum).backward()
            loss_acc_t += loss.detach() / args.grad_accum
        if masks is not None:
            set_posthoc_mask(model, None)
        if reducer is not None:
            reducer.finish()
            dist.all_reduce(loss_acc_t)
        if world > 1 and args.rank_mix_period:
            for _p in model.parameters():
                if _p.requires_grad and _p.grad is None:
                    _p.grad = torch.zeros_like(_p)
        if world > 1 and reducer is None:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if args.ddp_reduce_chunk_mb > 0:
                _cap = args.ddp_reduce_chunk_mb * 1024 * 1024
                _cur, _cur_b = ([], 0)

                def _flush(_c):
                    _flat = torch._utils._flatten_dense_tensors(_c)
                    dist.all_reduce(_flat)
                    for _g, _gs in zip(_c, torch._utils._unflatten_dense_tensors(_flat, _c)):
                        _g.copy_(_gs)
                for _g in grads:
                    _cur.append(_g)
                    _cur_b += _g.numel() * _g.element_size()
                    if _cur_b >= _cap:
                        _flush(_cur)
                        _cur, _cur_b = ([], 0)
                if _cur:
                    _flush(_cur)
            else:
                flat = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat)
                for g, gs in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                    g.copy_(gs)
            dist.all_reduce(loss_acc_t)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        loss_acc = loss_acc_t.item()
        if not math.isfinite(loss_acc) or not math.isfinite(gnorm):
            raise RuntimeError(f'non-finite at step {step}: loss={loss_acc} gnorm={gnorm}')
        opt.step()
        if args.ffn_sort_every and step > 0 and (step % args.ffn_sort_every == 0) and (step < sched_steps * args.ffn_sort_until):
            if world > 1:
                for _b in model.blocks:
                    _f = getattr(_b, 'ffn', None)
                    if _f is not None and hasattr(_f, 'act_sq'):
                        dist.all_reduce(_f.act_sq)
                _fv = getattr(model, 'vocab', None)
                if _fv is not None and hasattr(_fv, 'act_sq'):
                    dist.all_reduce(_fv.act_sq)
            resort_ffn_units(model, opt)
            resort_vocab_rank(model, opt)
            if world > 1:
                with torch.no_grad():
                    _parts = []
                    for p in model.parameters():
                        q = p.detach().float()
                        if q.dim() >= 2:
                            q2 = q.reshape(q.shape[0], -1)
                            _r = torch.arange(1, q2.shape[0] + 1, device=q.device, dtype=torch.float32)
                            _c = torch.arange(1, q2.shape[1] + 1, device=q.device, dtype=torch.float32)
                            _parts.append((q2.sum(dim=1) * _r).sum() + (q2.sum(dim=0) * _c).sum())
                        else:
                            _n = torch.arange(1, q.numel() + 1, device=q.device, dtype=torch.float32)
                            _parts.append((q.reshape(-1) * _n).sum())
                    _s = torch.stack(_parts).sum()
                    _mx = _s.clone()
                    dist.all_reduce(_mx, op=dist.ReduceOp.MAX)
                    _mn = _s.clone()
                    dist.all_reduce(_mn, op=dist.ReduceOp.MIN)
                    if (_mx - _mn).abs().item() > 1e-06 * (_mx.abs().item() + 1.0):
                        raise RuntimeError(f'rank divergence after resort: {_mn.item()} vs {_mx.item()}')
        if args.ema:
            sh = getattr(model, '_ema', None)
            if sh is None:
                sh = {k: v.detach().clone().float() for k, v in canonical_state_dict(model).items() if v.dtype.is_floating_point}
                model._ema = sh
            with torch.no_grad():
                for k, v in canonical_state_dict(model).items():
                    if k in sh:
                        sh[k].mul_(args.ema).add_(v.float(), alpha=1 - args.ema)
        if rank == 0 and step % args.log_every == 0:
            tps = tokens_per_step * (step + 1 - start_step) / (time.perf_counter() - t0)
            try:
                _rl = {'t': round(time.time(), 1), 'step_s': round(time.perf_counter() - _rl_t_step, 3), 'ks': _rl_ks, **({'fs': _rl_fs} if args.budget_2d else {}), 'n_full': sum((1 for _k in _rl_ks if _k >= args.k_max)), **({'masks': _rl_masks} if _rl_masks else {})}
            except Exception:
                _rl = {}
            with open(log_path, 'a') as lg:
                lg.write(json.dumps({'step': step, 'tokens': (step + 1) * tokens_per_step, 'loss': round(loss_acc, 5), 'K': -1 if permb_active else K, 'lr': args.lr * mult, 'gnorm': round(gnorm, 3), 'clipped': bool(gnorm > args.grad_clip), 'loss_full_mb': round(_lp_full.item() / max(_n_full_mb, 1), 5), 'loss_narrow_mb': round(_lp_narrow.item() / max(_n_narrow_mb, 1), 5), 'n_full_mb': _n_full_mb, 'n_narrow_mb': _n_narrow_mb, 'narrow_ce_scale': args.narrow_ce_scale, 'tok_per_s': round(tps), 'mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), 'res_gb': round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), **_rl}) + '\n')
            kd = 'mb' if permb_active else f'{K:>2}'
            _fullstr = f'full={n_full}/{accum_eff} ' if args.full_ramp_start > 0 else ''
            print(f'step {step}/{total_steps} K={kd} {_fullstr}loss={loss_acc:.4f} gnorm={gnorm:.2f} {tps / 1000.0:.1f} ktok/s', flush=True)
        if args.gramian_sort_every and step and (step % args.gramian_sort_every == 0) and (step < int(total_steps * args.gsbd_freeze_frac)):
            energies = gsbd.probe_energies(model, probe, device).clone()
            gsbd_ema = energies if gsbd_ema is None else args.gsbd_beta * gsbd_ema + (1 - args.gsbd_beta) * energies
            sort_log = gsbd.resort_model(model, opt, gsbd_ema, deadband=args.gsbd_deadband)
            for i, entry in enumerate(sort_log):
                perm = torch.tensor(entry['perm'], device=gsbd_ema.device)
                gsbd_ema[i] = gsbd_ema[i][perm]
            moved = sum((e['moved'] for e in sort_log))
            if rank != 0:
                pass
            with open(log_path, 'a') as lg:
                lg.write(json.dumps({'step': step, 'gsbd_sort': sort_log}) + '\n')
            print(f'  gsbd sort @step {step}: {moved} channels moved across {len(sort_log)} layers', flush=True)
        last = step == total_steps - 1
        if rank == 0 and (step % args.validate_every_steps == 0 or last):
            val = validate(model, val_stream, args, device)
            ppl = {k: round(math.exp(v), 3) for k, v in val.items()}
            with open(log_path, 'a') as lg:
                lg.write(json.dumps({'step': step, 'val_loss': val, 'val_ppl': ppl}) + '\n')
            print(f'  val ppl @step {step}: {ppl}', flush=True)
            if masks is not None:
                vm = validate_masks(model, val_stream, args, device, masks)
                vmp = {k: round(math.exp(v), 3) for k, v in vm.items()}
                with open(log_path, 'a') as lg:
                    lg.write(json.dumps({'step': step, 'val_mask_loss': vm, 'val_mask_ppl': vmp}) + '\n')
                print(f'  val ppl per mask @step {step}: {vmp}', flush=True)
            if args.full_adaptive:
                _f0 = (args.full_microbatches if args.full_microbatches else (accum_eff + 1) // 2) / accum_eff
                adapt_f, adapt_w, dwa_hist = dwa_update(val, dwa_hist, gap_ks, args.k_max, _f0, args.full_adaptive_temp, args.full_adaptive_min, args.full_adaptive_max, f_prev=adapt_f, rate=args.full_adaptive_rate, floor=args.full_adaptive_floor)
                with open(log_path, 'a') as lg:
                    lg.write(json.dumps({'step': step, 'adaptive': {'f': adapt_f, 'narrow_w': None if adapt_w is None else {f'K{k}': round(w, 4) for k, w in zip(gap_ks, adapt_w)}}}) + '\n')
                print(f'  adaptive share @step {step}: f={adapt_f} narrow=' + ('fixed' if adapt_w is None else ', '.join((f'K{k}={w:.3f}' for k, w in zip(gap_ks, adapt_w)))), flush=True)
            if args.budget_gap_sampling:
                gap_w = gap_weights_from_val(val, gap_ks, args.k_max)
                print(f'  gap-sampling weights @step {step}: ' + (', '.join((f'K{k}={w:.3f}' for k, w in zip(gap_ks, gap_w))) if gap_w else 'uniform'), flush=True)
        if args.budget_gap_sampling and world > 1 and (step % args.validate_every_steps == 0 or last):
            buf = torch.zeros(len(gap_ks) + 1, device=device)
            if rank == 0 and gap_w is not None:
                buf[0] = 1.0
                buf[1:] = torch.tensor(gap_w, device=device)
            dist.broadcast(buf, src=0)
            gap_w = buf[1:].tolist() if buf[0].item() > 0.5 else None
        if args.full_adaptive and world > 1 and (step % args.validate_every_steps == 0 or last):
            buf = torch.zeros(len(gap_ks) + 2, device=device)
            if rank == 0 and adapt_f is not None:
                buf[0] = 1.0
                buf[1] = float(adapt_f)
                buf[2:] = torch.tensor(adapt_w, device=device)
            dist.broadcast(buf, src=0)
            if buf[0].item() > 0.5:
                adapt_f, adapt_w = (float(buf[1].item()), buf[2:].tolist())
            else:
                adapt_f, adapt_w = (None, None)
        if rank == 0 and (step and step % args.checkpoint_every_steps == 0 or last):
            tmp = out / ('latest.pt' if os.environ.get('ESSH_CKPT_DIRECT') == '1' else 'latest.pt.tmp')
            torch.save({'step': step + 1, 'model': canonical_state_dict(model), 'opt': opt.state_dict(), 'budget_rng': budget_rng.getstate(), 'budget_rng2': budget_rng2.getstate(), 'dwa_hist': dwa_hist if args.full_adaptive else None, 'gsbd_ema': None if gsbd_ema is None else gsbd_ema.cpu(), 'cfg': cfg, 'arm': args.arm}, tmp)
            tmp.replace(latest)
    if rank == 0:
        torch.save({'step': total_steps, 'model': canonical_state_dict(model), 'cfg': cfg, 'arm': args.arm, **({'mask_set': masks} if masks is not None else {})}, out / 'final.pt')
        if getattr(model, '_ema', None) is not None:
            torch.save({'model': dict(model._ema), 'cfg': cfg, 'arm': args.arm + '-ema'}, out / 'final_ema.pt')
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    print('DONE', flush=True)
if __name__ == '__main__':
    main()
