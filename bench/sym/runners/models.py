from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
for part in ('../../essh', '../../essh/ms_ssd', '../../bench'):
    sys.path.insert(0, str(ROOT / part))
sys.path.insert(0, str(ROOT / 'runners'))
import bench_decode_1p5b as H
import bench_matched as M
from block_v2 import MambaBlock, SWABlock
from coverage_models import materialize
from decode_fused import FusedV2Decoder, _pack_swa_layer, _rmsnorm
from model_variants import build_model
from nested_baselines import export_baseline, retained_parameter_count

def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def configure_precision():
    import torch._inductor.config as config
    config.emulate_precision_casts = True
    config.force_same_precision = True
    config.eager_numerics.division_rounding = True
    config.eager_numerics.disable_ftz = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    from mamba_ssm.modules import mamba3
    for name in ('apply_rotary_qk_inference_fwd', 'mamba3_step_fn'):
        implementation = getattr(mamba3, name)
        if implementation is None:
            raise RuntimeError(f'Official Mamba-3 primitive is unavailable: {name}')
        setattr(mamba3, name, torch.compiler.disable(implementation))

@dataclass
class Model:
    network: torch.nn.Module
    implementation: str
    vocabulary: int
    info: dict

    def forward(self, tokens):
        return self.network(tokens)

def cast_native_mamba(model):
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.modules.mamba3 import Mamba3
    version = model.cfg['mamba_version']
    first = next((block.mixer for block in model.blocks if isinstance(block, MambaBlock)))
    arguments = dict(d_model=first.d_model, headdim=first.headdim, d_state=first.d_state, expand=2, device='meta', dtype=torch.bfloat16)
    template = Mamba2(**arguments) if version == 2 else Mamba3(**arguments, is_mimo=False, mimo_rank=1)
    native_types = {name: parameter.dtype for name, parameter in template.named_parameters()}
    for name, parameter in model.named_parameters():
        local = name.partition('.mixer.')
        dtype = native_types[local[2]] if local[1] else torch.bfloat16
        parameter.data = parameter.detach().to(dtype=dtype)
    for name, buffer in model.named_buffers():
        if buffer.is_floating_point() and '.mixer.' not in name:
            buffer.data = buffer.detach().bfloat16()
    return model

def build_case(spec, validation_tokens):
    name, capacity = (spec['name'], spec.get('capacity', 32))
    if 'random_parent_cfg' in spec:
        from kit_models import build_random_essh
        network, info = build_random_essh(capacity, ROOT / spec['random_parent_cfg'], 'cuda', validation_tokens)
        if 'parameters' in spec and info['parameters'] != spec['parameters']:
            raise ValueError(f"{name}: expected {spec['parameters']} parameters, constructed {info['parameters']}")
        network.eval().requires_grad_(False)
        return Model(network, spec['implementation'], network.cfg['vocab_size'], info)
    if 'checkpoint' not in spec:
        torch.manual_seed(1234)
        network = M.build(torch, H, name, 'cuda')
        return Model(network, name, 128256, dict(weights='parameter-matched initialized baseline', parameters=M.SPECS[name]['params']))
    path = Path(spec['checkpoint'])
    digest = sha256(path)
    if spec.get('sha256') and spec['sha256'] != digest:
        raise ValueError(f'Checkpoint identity changed: {path}')
    checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    cfg = dict(checkpoint['cfg'])
    for key, expected in spec['expected_cfg'].items():
        if cfg.get(key) != expected:
            raise ValueError(f'{name}: expected {key}={expected}, found {cfg.get(key)}')
    if checkpoint.get('step') != spec['step']:
        raise ValueError(f"{name}: wrong checkpoint stage, step {checkpoint.get('step')}")
    parent = build_model(cfg)
    state = {key.replace('._orig_mod.', '.').removeprefix('_orig_mod.'): value for key, value in checkpoint['model'].items()}
    missing, extra = parent.load_state_dict(state, strict=False)
    if extra or any((not key.endswith('.act_sq') for key in missing)):
        raise ValueError(f'{name}: checkpoint state mismatch {missing}, {extra}')
    del checkpoint, state
    parent = parent.cuda().eval().requires_grad_(False)
    kind = spec['implementation']
    if kind == 'legacy':
        network = parent
    elif capacity == cfg['k_max']:
        network = parent
    else:
        with torch.autocast('cuda', torch.bfloat16):
            reference = parent(validation_tokens, capacity=capacity).float()
        if kind in ('mat', 'hybrid_m3'):
            expected_count = retained_parameter_count(parent, capacity)
            network = export_baseline(parent, capacity).eval()
        else:
            network = materialize(parent, capacity, 'cuda').eval()
            expected_count = sum((p.numel() for p in network.parameters()))
        with torch.autocast('cuda', torch.bfloat16):
            retained = network(validation_tokens).float()
        difference = (reference - retained).norm() / reference.norm().clamp_min(1e-08)
        if not torch.isfinite(difference) or difference.item() > 0.01:
            raise ValueError(f'{name}: parent/export disagreement {difference.item()}')
        if sum((p.numel() for p in network.parameters())) != expected_count:
            raise ValueError(f'{name}: export parameter count mismatch')
    count = sum((p.numel() for p in network.parameters()))
    if 'parameters' in spec and count != spec['parameters']:
        raise ValueError(f"{name}: expected {spec['parameters']} parameters, constructed {count}")
    info = dict(checkpoint=str(path), checkpoint_sha256=digest, checkpoint_step=spec['step'], weights=spec['weights'], capacity=capacity, parameters=count, swa_layers=cfg.get('swa_layers', []), window=cfg.get('swa_window'), export_relative_l2=0.0 if network is parent else difference.item())
    del parent
    if cfg.get('mamba_baseline'):
        cast_native_mamba(network)
    elif kind == 'legacy':
        for parameter in network.parameters():
            parameter.data = parameter.detach().bfloat16()
    else:
        network.bfloat16()
    for block in network.blocks:
        if isinstance(block, SWABlock):
            block.long_chunked = True
    network.eval().requires_grad_(False)
    return Model(network, kind, cfg['vocab_size'], info)

class HybridStep:

    def __init__(self, network, version):
        self.network = network
        self.version = version
        self.swa_packs = {i: _pack_swa_layer(block) for i, block in enumerate(network.blocks) if isinstance(block, SWABlock)}
        self.swa_order = {i: j for j, i in enumerate(self.swa_packs)}
        self.ffn = {i: torch.cat((block.ffn.w_gate.weight, block.ffn.w_up.weight), dim=0) for i, block in enumerate(network.blocks) if hasattr(block, 'ffn')}
        if self.swa_packs:
            self.angles = torch.stack([pack['inv64'] for pack in self.swa_packs.values()])
            self.rotation = torch.stack((self.angles.cos(), self.angles.sin()), -1)
            self.phase = torch.empty_like(self.rotation)
            self.resync(0)

    def resync(self, position):
        if self.swa_packs:
            angle = self.angles * position
            self.phase.copy_(torch.stack((angle.cos(), angle.sin()), -1))

    def cache(self, batch):
        result = []
        for block in self.network.blocks:
            if isinstance(block, SWABlock):
                shape = (batch, block.kv_heads, block.window, block.hd)
                result.append({key: torch.zeros(shape, device='cuda', dtype=torch.bfloat16) for key in ('k', 'v')})
            else:
                result.append(list(block.mixer.allocate_inference_cache(batch, 1)))
        return result

    def step(self, tokens, states, slot, mask):
        x = self.network.emb(tokens)
        phase = self.phase.float() if self.swa_packs else None
        for i, (block, cache) in enumerate(zip(self.network.blocks, states)):
            h = _rmsnorm(x, block.norm1.weight, block.norm1.eps)
            if i in self.swa_packs:
                y = FusedV2Decoder._swa_step(self, self.swa_packs[i], cache, h, phase[self.swa_order[i]], slot, mask)
            elif self.version == 3:
                y = block.mixer.step(h, *cache)[0]
            else:
                y = block.mixer.step(h.unsqueeze(1), *cache)[0].squeeze(1)
            x = x + y
            if i in self.ffn:
                h = _rmsnorm(x, block.norm2.weight, block.norm2.eps)
                gate, up = F.linear(h, self.ffn[i]).chunk(2, dim=-1)
                x = x + F.linear(F.silu(gate) * up, block.ffn.w_down.weight)
        if self.swa_packs:
            c, s = self.phase.unbind(-1)
            rc, rs = self.rotation.unbind(-1)
            self.phase.copy_(torch.stack((c * rc - s * rs, c * rs + s * rc), -1))
        return self.network.head(self.network.norm_f(x))

class Decoder:

    def __init__(self, model):
        self.model = model
        self.engine = None
        if model.implementation == 'essh':
            self.engine = FusedV2Decoder(model.network, model.network.cfg['k_max'])
        elif model.implementation in ('mat', 'hybrid_m3'):
            self.engine = HybridStep(model.network, 2 if model.implementation == 'mat' else 3)

    def reset(self, position):
        if self.engine:
            self.engine.resync(position)

    def cache(self, batch):
        network, kind = (self.model.network, self.model.implementation)
        if kind == 'essh':
            return H.init_states_ours(network, batch, fill='zeros')
        if kind in ('hybrid_m3', 'mat'):
            return self.engine.cache(batch)
        if kind == 'tfpp':
            return H.init_caches_tfpp(network, batch, 2048)
        if kind in ('m2step', 'm3siso', 'm3mimo'):
            return [list(block.mixer.allocate_inference_cache(batch, 1)) for block in network.blocks]
        raise ValueError(f'{kind} has no released incremental decoder')

    def step(self, tokens, states, slot, mask=None, position=2048):
        if self.engine:
            return self.engine.step(tokens, states, slot, mask)
        if self.model.implementation == 'tfpp':
            return H.tfpp_step(self.model.network, states, tokens, position)
        function = H.m2_step if self.model.implementation == 'm2step' else H.m3_step
        return function(self.model.network, states, tokens)
