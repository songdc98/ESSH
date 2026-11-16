import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(os.environ.get('ESSH_ROOT', str(Path(__file__).resolve().parents[1])))
FALLBACK_DATA = os.environ.get('ESSH_VAL_DIR', os.environ.get('ESSH_DATA_GPT2_30B', 'data/fineweb_edu_gpt2_30b'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import V2LM, mixer_k
from export_tiers import ffn_width
VAL_BATCHES, VAL_BS, L = (16, 8, 2048)

def load_val(data_dir):
    man = json.loads((Path(data_dir) / 'manifest.json').read_text())
    dt = np.uint32 if 'uint32' in man.get('dtype', 'uint16') else np.uint16
    return (np.memmap(Path(data_dir) / man['val_file'], dtype=dt, mode='r'), man['val_file'])

@torch.no_grad()
def ppl(model, val, cap, dev, vocab):
    tot, n = (0.0, 0)
    for b in range(VAL_BATCHES):
        start = b * VAL_BS * L
        seg = torch.from_numpy(val[start:start + VAL_BS * L + 1].astype(np.int64)).to(dev)
        x, y = (seg[:-1].view(VAL_BS, L), seg[1:].view(VAL_BS, L))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x, cap)
        tot += F.cross_entropy(lg.float().view(-1, lg.shape[-1]), y.view(-1), reduction='sum').item()
        n += y.numel()
    return math.exp(tot / n)

@torch.no_grad()
def ppl2(model, val, cm, cf, dev):
    tot, n = (0.0, 0)
    for b in range(VAL_BATCHES):
        start = b * VAL_BS * L
        seg = torch.from_numpy(val[start:start + VAL_BS * L + 1].astype(np.int64)).to(dev)
        x, y = (seg[:-1].view(VAL_BS, L), seg[1:].view(VAL_BS, L))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x, cm, ffn_capacity=cf)
        tot += F.cross_entropy(lg.float().view(-1, lg.shape[-1]), y.view(-1), reduction='sum').item()
        n += y.numel()
    return math.exp(tot / n)

def count_params_matmamba(cfg, K):
    d, nl, kmax = (cfg['d_model'], cfg['n_layers'], cfg['k_max'])
    p = int(cfg.get('mamba_headdim') or 64)
    di = 2 * d
    H = di // p
    ds, g, w = (128, 1, 4)
    nh = max(1, int(round(H * K / kmax)))
    d_i = nh * p
    per = d * (2 * d_i + 2 * g * ds + nh) + (d_i + 2 * g * ds) * (w + 1) + 3 * nh + d_i + d_i * d + d
    nff = 0
    if not cfg.get('mamba_no_ffn'):
        nff = ffn_width(cfg, K)
        per += d + 3 * d * nff
    return (nl * per + cfg['vocab_size'] * d + d, nh, nff)

def count_params(cfg, K):
    if cfg.get('mamba_nested'):
        return count_params_matmamba(cfg, K)
    Pc = cfg.get('head_dim') or cfg['d_model'] // cfg['k_max']
    Km, nff = (mixer_k(cfg, K), ffn_width(cfg, K))
    with torch.device('meta'):
        m = V2LM(dict(cfg, k_max=Km, head_dim=Pc, d_ff=nff))
    return (sum((p.numel() for p in m.parameters())), Km, nff)

def mixers(model):
    return [(name, mod) for name, mod in model.named_modules() if hasattr(mod, 'out_proj') and hasattr(mod, 'rho_raw')]

@torch.no_grad()
def energy_profile(model, val, dev):
    mods = mixers(model)
    K = mods[0][1].k_max
    P = mods[0][1].P
    acc = torch.zeros(len(mods), K, dtype=torch.float64, device=dev)
    cur = {}
    hooks = [mod.register_forward_hook(lambda m, inp, out, li=li: cur.__setitem__(li, out.float().pow(2).mean().item())) for li, (_, mod) in enumerate(mods)]
    full = [mod.out_proj.weight.detach().clone() for _, mod in mods]
    nb = 4
    for k in range(K):
        for (_, mod), w in zip(mods, full):
            mod.out_proj.weight.zero_()
            mod.out_proj.weight[:, k * P:(k + 1) * P].copy_(w[:, k * P:(k + 1) * P])
        for b in range(nb):
            start = b * VAL_BS * L
            seg = torch.from_numpy(val[start:start + VAL_BS * L + 1].astype(np.int64)).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                model(seg[:-1].view(VAL_BS, L), K)
            for li in cur:
                acc[li, k] += cur[li] / nb
    for (_, mod), w in zip(mods, full):
        mod.out_proj.weight.copy_(w)
    for h in hooks:
        h.remove()
    e = acc.cpu()
    return dict(per_layer=e.tolist(), mean=e.mean(0).tolist())

@torch.no_grad()
def knockout_profile(model, val, dev, vocab, base):
    mods = mixers(model)
    K = mods[0][1].k_max
    P = mods[0][1].P
    out = []
    for k in range(K):
        saved = [mod.out_proj.weight[:, k * P:(k + 1) * P].clone() for _, mod in mods]
        for _, mod in mods:
            mod.out_proj.weight[:, k * P:(k + 1) * P].zero_()
        out.append(ppl(model, val, K, dev, vocab) - base)
        for (_, mod), w in zip(mods, saved):
            mod.out_proj.weight[:, k * P:(k + 1) * P].copy_(w)
    return out

def spearman(a):
    a = np.asarray(a)
    r = np.argsort(np.argsort(-a)) + 1
    idx = np.arange(1, len(a) + 1)
    return float(1 - 6 * ((r - idx) ** 2).sum() / (len(a) * (len(a) ** 2 - 1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='')
    ap.add_argument('--knockout', default='')
    ap.add_argument('--extra', default='')
    ap.add_argument('--args-from', default='train_essh_370m_3b7_s197')
    ap.add_argument('--grid2d', action='store_true')
    ap.add_argument('--init', action='store_true')
    ap.add_argument('--out', default=str(ROOT / 'results/frontier'))
    a = ap.parse_args()
    dev = torch.device('cuda')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ko = set(filter(None, a.knockout.split(',')))
    items = [(arm, ROOT / 'runs' / arm / 'final.pt', arm) for arm in filter(None, a.arms.split(','))]
    items += [(kv.split('=')[0], Path(kv.split('=')[1]), a.args_from) for kv in filter(None, a.extra.split(','))]
    for arm, ck, argsarm in items:
        t0 = time.time()
        blob = torch.load(ck, map_location='cpu', weights_only=False)
        cfg = blob['cfg']
        args0 = json.loads(open(ROOT / 'runs' / argsarm / 'log.jsonl').readline())
        args0 = args0.get('argv') or args0.get('args') or args0
        data_dir = args0['data_dir']
        try:
            ok = (Path(data_dir) / 'manifest.json').exists()
        except PermissionError:
            ok = False
        if not ok:
            data_dir = FALLBACK_DATA
        val, val_file = load_val(data_dir)
        model = V2LM(cfg)
        model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in blob['model'].items()}, strict=False)
        model = model.to(dev).eval()
        vocab = None
        kmax = cfg['k_max']
        res = dict(arm=arm, checkpoint=str(ck), step=blob.get('step'), protocol=dict(data_dir=data_dir, val_file=val_file, val_batches=VAL_BATCHES, val_batch_size=VAL_BS, seq_len=L, dtype='bf16-autocast', capacity_call='model(x, c)'), cfg=dict(((k, cfg[k]) for k in ('d_model', 'n_layers', 'd_ff', 'k_max', 'r_modes', 'mixer_frac_exp', 'ffn_frac_exp', 'swa_layers') if k in cfg)), tiers={})
        tiers = list(range(2, kmax + 1))
        for c in tiers:
            p, Km, nff = count_params(cfg, c)
            res['tiers'][c] = dict(ppl=round(ppl(model, val, c, dev, vocab), 4), params=p, K_mix=Km, n_ff=nff, rho=round(p / count_params(cfg, kmax)[0], 4))
        full = res['tiers'][kmax]['ppl']
        if a.grid2d:
            S2 = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32]
            grid = {}
            for cm in S2:
                for cf in S2:
                    Km, nff = (mixer_k(cfg, cm), ffn_width(cfg, cf))
                    with torch.device('meta'):
                        mm = V2LM(dict(cfg, k_max=Km, head_dim=cfg.get('head_dim') or cfg['d_model'] // cfg['k_max'], d_ff=nff))
                    pc = sum((p.numel() for p in mm.parameters()))
                    grid[f'{cm},{cf}'] = dict(c_mix=cm, c_ff=cf, K_mix=Km, n_ff=nff, params=pc, ppl=round(ppl2(model, val, cm, cf, dev), 4))
            res['grid2d'] = grid
        if mixers(model):
            res['energy'] = energy_profile(model, val, dev)
            res['energy']['spearman_vs_index'] = spearman(res['energy']['mean'])
        else:
            res['energy'] = None
        if arm in ko and mixers(model):
            kp = knockout_profile(model, val, dev, vocab, full)
            res['knockout'] = dict(delta_ppl=kp, spearman_vs_index=spearman(kp))
        json.dump(res, open(Path(a.out) / f'{arm}_frontier31.json', 'w'), indent=1)
        print(f"{arm}: full {full:.3f} c=2 {res['tiers'][2]['ppl']:.3f} energy-spearman {(res['energy'] or {}).get('spearman_vs_index', float('nan')):.3f}" + (f" knockout-spearman {res['knockout']['spearman_vs_index']:.3f}" if arm in ko else '') + f' ({time.time() - t0:.0f}s)', flush=True)
        if a.init and a.arms and (arm == a.arms.split(',')[0]):
            torch.manual_seed(0)
            m0 = V2LM(cfg)
            m0.init_from_fits(str(ROOT / 'essh' / Path(args0['fits']).name))
            m0 = m0.to(dev).eval()
            e0 = energy_profile(m0, val, dev)
            e0['spearman_vs_index'] = spearman(e0['mean'])
            json.dump(dict(arm='init-hankel', cfg=res['cfg'], energy=e0, ppl_full=round(ppl(m0, val, kmax, dev, vocab), 2)), open(Path(a.out) / 'init-hankel_frontier31.json', 'w'), indent=1)
            print(f"init-hankel: energy-spearman {e0['spearman_vs_index']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()
if __name__ == '__main__':
    main()
