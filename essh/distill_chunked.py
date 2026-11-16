from __future__ import annotations
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def _chunk_terms(hc, htc, yc, W, obj: str):
    lg = F.linear(hc, W)
    lsm = F.log_softmax(lg, dim=-1, dtype=torch.float32)
    ce = F.nll_loss(lsm, yc, reduction='sum')
    if htc is None:
        return (ce, ce.new_zeros(()))
    with torch.no_grad():
        tsm = F.log_softmax(F.linear(htc, W), dim=-1, dtype=torch.float32)
    if obj == 'tv':
        div = 0.5 * (lsm.exp() - tsm.exp()).abs().sum(-1).sum()
    else:
        div = (tsm.exp() * (tsm - lsm)).sum()
    return (ce, div)

def chunked_ce_distill_loss(h, y, W, h_teacher, chunk: int, lam: float, obj: str='tv', narrow_distill_only: bool=False):
    hf = h.reshape(-1, h.shape[-1])
    yf = y.reshape(-1)
    htf = h_teacher.reshape(-1, h_teacher.shape[-1]).detach() if h_teacher is not None else None
    n = hf.shape[0]
    ce_tot = hf.new_zeros((), dtype=torch.float32)
    div_tot = hf.new_zeros((), dtype=torch.float32)

    def f(hc, htc, yc):
        ce, div = _chunk_terms(hc, htc, yc, W, obj)
        return torch.stack([ce, div])
    for i in range(0, n, chunk):
        out = checkpoint(f, hf[i:i + chunk], None if htf is None else htf[i:i + chunk], yf[i:i + chunk], use_reentrant=False)
        ce_tot = ce_tot + out[0]
        div_tot = div_tot + out[1]
    loss = ce_tot / n
    if narrow_distill_only:
        loss = loss * 0.0
    if htf is not None and lam > 0:
        loss = loss + lam * (div_tot / n)
    return loss
