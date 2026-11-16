import torch
import torch.nn.functional as F

class MergedFFN(torch.nn.Module):

    def __init__(self, ffn):
        super().__init__()
        self.d_ff = ffn.w_gate.weight.shape[0]
        self.w_gu = torch.nn.Parameter(torch.cat([ffn.w_gate.weight.detach(), ffn.w_up.weight.detach()], dim=0).contiguous(), requires_grad=False)
        self.w_down = ffn.w_down

    def forward(self, x):
        g, u = F.linear(x, self.w_gu).split(self.d_ff, dim=-1)
        return self.w_down(F.silu(g) * u)

def merge_ffns(model):
    before = sum((p.numel() for p in model.parameters()))
    n = 0
    for block in model.blocks:
        ffn = getattr(block, 'ffn', None)
        if ffn is not None and hasattr(ffn, 'w_gate') and hasattr(ffn, 'w_up'):
            block.ffn = MergedFFN(ffn)
            n += 1
    after = sum((p.numel() for p in model.parameters()))
    if after != before:
        raise RuntimeError(f'merge changed parameter count {before} -> {after}')
    return n
