from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
for part in ('../../essh', '../../essh/ms_ssd', '../../bench', 'runners'):
    p = str(ROOT / part)
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
CFG_PATH = ROOT / 'config' / 'essh_1p5b_cfg.json'
TIER_K = {'T1': 2, 'T2': 4, 'T3': 7, 'T4': 10, 'T5': 13, 'T6': 17, 'T7': 20, 'T8': 24, 'T9': 28, 'T10': 32}
TIER_PARAMS = {'T1': 474479304, 'T2': 574901715, 'T3': 716138295, 'T4': 827570754, 'T5': 931219188, 'T6': 1075681791, 'T7': 1168320177, 'T8': 1290762684, 'T9': 1416431214, 'T10': 1531089696}
RANDOM_TAG = 'random_seed1234'

def load_cfg(path=CFG_PATH):
    return json.loads(Path(path).read_text())

def _parent(cfg, device):
    import bench_decode_1p5b as H
    from model_variants import build_model
    torch.manual_seed(1234)
    with torch.device(device):
        parent = build_model(dict(cfg))
    with torch.no_grad():
        H._randomize_spectral(parent)
    return parent.eval().requires_grad_(False)

def build_random_essh(capacity, cfg_path=CFG_PATH, device='cuda', validation_tokens=None, parent=None):
    from coverage_models import materialize
    from block_v2 import SWABlock
    cfg = load_cfg(cfg_path)
    own_parent = parent is None
    if own_parent:
        parent = _parent(cfg, device)
    difference = 0.0
    if capacity == cfg['k_max']:
        network = parent
    else:
        network = materialize(parent, capacity, device).eval().requires_grad_(False)
        if validation_tokens is not None:
            with torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
                reference = parent(validation_tokens, capacity=capacity).float()
                retained = network(validation_tokens).float()
            difference = ((reference - retained).norm() / reference.norm().clamp_min(1e-08)).item()
            if not torch.isfinite(torch.tensor(difference)) or difference > 0.01:
                raise ValueError(f'capacity {capacity}: parent/export disagreement {difference}')
    network = network.bfloat16().eval().requires_grad_(False)
    for block in network.blocks:
        if isinstance(block, SWABlock):
            block.long_chunked = True
    count = sum((p.numel() for p in network.parameters()))
    info = dict(weights='random parameter-matched shape benchmark, seed 1234; trained 1.5B configuration; A100 export path (build_model + materialize)', checkpoint=None, checkpoint_sha256=RANDOM_TAG, capacity=capacity, parameters=count, swa_layers=network.cfg.get('swa_layers', []), window=network.cfg.get('swa_window'), export_relative_l2=difference)
    if own_parent and network is not parent:
        del parent
    return (network, info)

def tier_of(capacity):
    return next((t for t, k in TIER_K.items() if k == capacity))

def counts_on_meta(cfg_path=CFG_PATH):
    from coverage_models import export_config
    from model_variants import build_model
    cfg = load_cfg(cfg_path)
    out = {}
    for tier, k in TIER_K.items():
        ec = dict(cfg) if k == cfg['k_max'] else export_config(dict(cfg, arch_variant='essh'), k)
        with torch.device('meta'):
            m = build_model(dict(ec))
        out[tier] = dict(capacity=k, parameters=sum((p.numel() for p in m.parameters())), k_max=ec['k_max'], d_ff=ec['d_ff'])
    return out
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', action='store_true')
    a = ap.parse_args()
    if a.counts:
        res = counts_on_meta()
        bad = {t: (v['parameters'], TIER_PARAMS[t]) for t, v in res.items() if t in TIER_PARAMS and v['parameters'] != TIER_PARAMS[t]}
        print(json.dumps(dict(counts=res, mismatches_vs_recorded=bad), indent=2))
        raise SystemExit(1 if bad else 0)
