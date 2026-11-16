import copy
import torch
import torch.nn.functional as F
from block_v2 import SwiGLU, mixer_k
from model_variants import OriginalV2LM as V2LM
from export_tiers import ffn_width, slice_state

def parameter_count(cfg):
    with torch.device('meta'):
        model = V2LM(cfg)
    return sum((p.numel() for p in model.parameters()))

def configure_ffn_only(cfg):
    if 'ffn_only_widths' not in cfg:
        ref = dict(cfg, mixer_fixed=False, arch_variant='essh')
        full = parameter_count(ref)
        per_width = 3 * cfg['d_model'] * cfg['n_layers']
        floor = full - per_width * cfg['d_ff']
        widths, match = ({}, {})
        for k in range(1, cfg['k_max'] + 1):
            ec = dict(ref, k_max=mixer_k(ref, k), d_ff=ffn_width(ref, k), head_dim=cfg.get('head_dim') or cfg['d_model'] // cfg['k_max'])
            target = parameter_count(ec)
            raw = (target - floor) / per_width
            width = min(cfg['d_ff'], max(64, 32 * round(raw / 32)))
            if k == cfg['k_max']:
                width = cfg['d_ff']
            widths[str(k)] = width
            match[str(k)] = dict(reference_parameters=target, ffn_width=width, actual_parameters=floor + per_width * width, relative_parameter_difference=(floor + per_width * width) / target - 1, feasible_with_min_width64=target >= floor + 64 * per_width)
        cfg['ffn_only_widths'] = widths
        cfg['ffn_only_matching'] = match
        cfg['ffn_only_non_ffn_parameter_floor'] = floor
    cfg['mixer_fixed'] = True

class MappedSwiGLU(SwiGLU):

    def forward(self, x, frac=1.0, K=None, clean_shared=False, slice_grad_scale=1.0, n_units=None):
        n = self.d_ff if K is None else self.capacity_widths[str(int(K))]
        if n == self.d_ff:
            return super().forward(x, frac=1.0, K=K, clean_shared=clean_shared, slice_grad_scale=slice_grad_scale)
        wg, wu, wd = (self.w_gate.weight[:n], self.w_up.weight[:n], self.w_down.weight[:, :n])
        if clean_shared:
            wg, wu, wd = (wg.detach(), wu.detach(), wd.detach())
        elif slice_grad_scale < 1.0:
            a = slice_grad_scale
            wg, wu, wd = [w * a + w.detach() * (1 - a) for w in (wg, wu, wd)]
        return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

def export_config(cfg, cap):
    is_ffn = cfg.get('arch_variant') == 'ffn_only'
    nff = cfg['ffn_only_widths'][str(cap)] if is_ffn else ffn_width(cfg, cap)
    ec = dict(cfg, k_max=mixer_k(cfg, cap), d_ff=nff, head_dim=cfg.get('head_dim') or cfg['d_model'] // cfg['k_max'])
    if is_ffn:
        ec['arch_variant'] = 'essh'
        for name in ('ffn_only_widths', 'ffn_only_matching', 'ffn_only_non_ffn_parameter_floor'):
            ec.pop(name, None)
    ec['elastic_ffn'] = False
    ec['mixer_frac_exp'] = 1.0
    return ec

def materialize(model, cap, device='cpu'):
    from model_variants import build_model
    cfg = model.cfg
    ec = export_config(cfg, cap)
    sd = slice_state(model.state_dict(), cfg, cap, cfg.get('per_mode_gates', False), cfg.get('per_mode_clock', False), Km=ec['k_max'], nff=ec['d_ff'])
    sub = build_model(ec)
    missing, unexpected = sub.load_state_dict(sd, strict=False)
    assert not unexpected and all((n.endswith('.act_sq') for n in missing)), (missing, unexpected)
    return sub.to(device)
