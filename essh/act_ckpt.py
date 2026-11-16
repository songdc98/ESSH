from __future__ import annotations
import torch
from torch.utils.checkpoint import checkpoint

class _LMProxy:
    __slots__ = ('_m', 'blocks')

    def __init__(self, model, segments):
        object.__setattr__(self, '_m', model)
        object.__setattr__(self, 'blocks', segments)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_m'), name)

def _segment_runner(blocks):

    def run(x, capacity, ffn_capacity=None):
        for blk in blocks:
            x = blk(x, capacity) if ffn_capacity is None else blk(x, capacity, ffn_capacity)
        return x
    return run

def _checkpointed(run):

    def seg(x, capacity, ffn_capacity=None):
        return checkpoint(run, x, capacity, ffn_capacity, use_reentrant=False, preserve_rng_state=False)
    return seg

def apply_act_checkpoint(model, every: int, mode: str='outside', compiled: bool=False, verbose: bool=True):
    if every <= 0:
        return model
    if mode not in ('outside', 'inside'):
        raise ValueError(f'act-checkpoint mode {mode!r}')
    if getattr(model, '_act_checkpoint', None):
        raise RuntimeError('activation checkpointing already applied')
    blocks = list(model.blocks)
    segments = []
    for i in range(0, len(blocks), every):
        seg = _checkpointed(_segment_runner(blocks[i:i + every]))
        if mode == 'inside' and compiled:
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = 256
            torch._dynamo.config.accumulated_cache_size_limit = 4096
            seg = torch.compile(seg, dynamic=False)
        segments.append(seg)
    proxy = _LMProxy(model, tuple(segments))
    lm_forward = type(model).forward

    def forward(tokens, capacity=None, return_hidden=False, ffn_capacity=None):
        return lm_forward(proxy, tokens, capacity, return_hidden, ffn_capacity)
    model.forward = forward
    model._act_checkpoint = dict(every=int(every), mode=mode, segments=len(segments), compiled_segments=bool(mode == 'inside' and compiled))
    if verbose:
        where = 'checkpoint wraps the (compiled) block modules' if mode == 'outside' else 'segment loop + checkpoint compiled as one graph' if compiled else 'eager segments'
        print(f'[act-checkpoint] every {every} block(s): {len(segments)} segments over {len(blocks)} blocks, mode={mode} ({where}), use_reentrant=False, no RNG stash', flush=True)
    return model

def tracked_act_sq(model):
    bufs = []
    for blk in model.blocks:
        ffn = getattr(blk, 'ffn', None)
        if ffn is None or not getattr(ffn, 'track_importance', False):
            continue
        a = getattr(ffn, 'act_sq', None)
        if a is not None:
            bufs.append(a)
    return bufs

class ActSqGuard:

    def __init__(self, model):
        self.bufs = tracked_act_sq(model) if model is not None else []
        self.snap = None

    def __enter__(self):
        if self.bufs:
            self.snap = [b.detach().clone() for b in self.bufs]
        return self

    def __exit__(self, *exc):
        if self.snap is not None:
            with torch.no_grad():
                for b, s in zip(self.bufs, self.snap):
                    b.copy_(s)
            self.snap = None
        return False
