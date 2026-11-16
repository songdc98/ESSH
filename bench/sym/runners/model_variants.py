from pathlib import Path
import importlib.util
import os
import sys
import torch
from torch import nn
torch.backends.cuda.enable_cudnn_sdp(False)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'essh'))
from block_v2 import V2LM as OriginalV2LM
from block_v2 import V2Block, MambaBlock

def legacy_module():
    name = '_legacy_mixer_module'
    if name not in sys.modules:
        origin = ROOT / 'source_origins'
        sys.path.insert(0, str(origin))
        spec = importlib.util.spec_from_file_location(name, origin / 'essm_LM.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]

class LegacyMixer(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        old = legacy_module()
        cache = os.environ.get('ESSH_LEGACY_BASIS_CACHE', str(ROOT / 'cache' / 'legacy_basis'))
        self.core = old.ESSMLayer(cache, cfg['d_model'], cfg['sequence_length'], cfg['k_max'], dp=0)
        self.k_max = cfg['k_max']

    def forward(self, x, capacity=None, dw=None):
        if dw is not None and dw != x.shape[-1]:
            raise ValueError('The legacy comparison fixes residual width.')
        length = x.shape[1]
        if length > self.core.L:
            raise ValueError(f'Legacy FFT filter length {self.core.L} < input length {length}')
        if length < self.core.L:
            x = torch.nn.functional.pad(x, (0, 0, 0, self.core.L - length))
        return self.core(x, K_rt=capacity)[0][:, :length]

def build_model(cfg, default_variant='essh', sequence_length=2048):
    cfg.setdefault('arch_variant', default_variant)
    cfg.setdefault('sequence_length', sequence_length)
    variant = cfg['arch_variant']
    if variant == 'ffn_only':
        from coverage_models import configure_ffn_only
        configure_ffn_only(cfg)
    model = OriginalV2LM(cfg)
    if variant == 'legacy_mixer':
        if cfg.get('mamba_baseline') or cfg.get('gdn_baseline'):
            raise ValueError('Legacy mixer cannot have a baseline override.')
        for blk in model.blocks:
            if isinstance(blk, V2Block):
                blk.mixer = LegacyMixer(cfg)
    elif variant in ('fixed_temporal', 'fixed_clock', 'fixed_gates'):
        for blk in model.blocks:
            if not isinstance(blk, V2Block):
                continue
            frozen = []
            if variant in ('fixed_temporal', 'fixed_clock'):
                frozen.append(blk.mixer.dt_proj.weight)
            if variant in ('fixed_temporal', 'fixed_gates'):
                frozen += [blk.mixer.write_gate.weight, blk.mixer.write_gate.bias, blk.mixer.read_gate.weight, blk.mixer.read_gate.bias]
            for p in frozen:
                p.requires_grad_(False)
                with torch.no_grad():
                    p.zero_()
    elif variant == 'real16':
        if cfg['r_modes'] != 16:
            raise ValueError('The real-pole control requires 16 scalar modes.')
        for blk in model.blocks:
            if isinstance(blk, V2Block):
                for p in [blk.mixer.theta, blk.mixer.c_sin]:
                    p.requires_grad_(False)
                    with torch.no_grad():
                        p.zero_()
    elif variant == 'mamba3_nested':
        from nested_baselines import NestedMamba3Block
        assert cfg.get('mamba_baseline') and cfg.get('mamba_version') == 3
        assert cfg.get('mamba_nested') and cfg.get('mamba_elastic')
        for block in model.blocks:
            if isinstance(block, MambaBlock):
                block.__class__ = NestedMamba3Block
                block.head_fraction_exponent = float(cfg.get('mixer_frac_exp', 0.5))
    elif variant == 'matmamba':
        from nested_baselines import NestedMamba2Block, AlignedProjection
        assert cfg.get('mamba_baseline') and cfg.get('mamba_version', 2) == 2
        assert cfg.get('mamba_nested') and cfg.get('mamba_no_ffn')
        for block in model.blocks:
            if isinstance(block, MambaBlock):
                block.__class__ = NestedMamba2Block
                block.mixer.in_proj.__class__ = AlignedProjection
    elif variant == 'ffn_only':
        from coverage_models import MappedSwiGLU
        for block in model.blocks:
            if hasattr(block, 'ffn'):
                block.ffn.__class__ = MappedSwiGLU
                block.ffn.capacity_widths = cfg['ffn_only_widths']
                block.ffn.full_capacity = cfg['k_max']
    elif variant != 'essh':
        raise ValueError(variant)
    if cfg.get('nested_export_heads'):
        from nested_baselines import shrink_mamba2_heads, shrink_mamba3_heads
        shrink = shrink_mamba3_heads if cfg['mamba_version'] == 3 else shrink_mamba2_heads
        for block in model.blocks:
            if isinstance(block, MambaBlock):
                shrink(block.mixer, int(cfg['nested_export_heads']))
    return model
