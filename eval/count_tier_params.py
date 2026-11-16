import os
import sys, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import V2LM, mixer_k
from export_tiers import ffn_width

def count(cfg, tiers):
    Pc = cfg.get('head_dim') or cfg['d_model'] // cfg['k_max']
    out = {}
    for K in tiers:
        Km = mixer_k(cfg, K)
        nff = ffn_width(cfg, K)
        cfg_k = dict(cfg, k_max=Km, head_dim=Pc, d_ff=nff)
        with torch.device('meta'):
            m = V2LM(cfg_k)
        out[K] = dict(params=sum((p.numel() for p in m.parameters())), K_mix=Km, n_ff=nff)
    return out
for spec in sys.argv[1:]:
    if spec.endswith('.pt'):
        b = torch.load(spec, map_location='cpu', weights_only=False, mmap=True)
        cfg = b['cfg']
        name = spec
    else:
        cfg = json.loads(spec)
        name = 'cfg:' + cfg.get('arm', '1p5b')
    tiers = [2, 4, 7, 10, 13, 17, 20, 24, 28, 32] if cfg['k_max'] == 32 else list(range(2, cfg['k_max'] + 1, max(1, cfg['k_max'] // 8)))
    res = count(cfg, tiers)
    print(name)
    [print('  c=%2d K_mix=%2d n_ff=%5d params=%d' % (K, v['K_mix'], v['n_ff'], v['params'])) for K, v in res.items()]
