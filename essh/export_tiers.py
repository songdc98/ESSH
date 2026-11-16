from __future__ import annotations
import os
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_v2 import V2LM, mixer_k
DATA = os.environ.get('ESSH_DATA_GPT2', 'data/fineweb_edu_gpt2_5b')

def ffn_width(cfg, K):
    if not cfg.get('elastic_ffn'):
        return cfg['d_ff']
    kmax = cfg['k_max']
    denom = int(cfg.get('ffn_floor_k', 0)) or kmax
    frac = min(1.0, max(1, K) / denom) ** float(cfg.get('ffn_frac_exp', 1.0))
    if frac >= 1.0:
        return cfg['d_ff']
    return max(64, int(cfg['d_ff'] * frac) // 64 * 64)

def slice_state(sd, cfg, K, per_mode_gates, per_mode_clock, Km=None, nff=None):
    Km = K if Km is None else Km
    r = cfg['r_modes']
    kmax = cfg['k_max']
    Pc = cfg.get('head_dim') or cfg['d_model'] // kmax
    n_ffn = ffn_width(cfg, K) if nff is None else int(nff)
    out = {}
    for name, t in sd.items():
        v = t
        if '.mixer.' in name:
            if 'in_proj.weight' in name:
                if t.shape[0] > kmax * Pc:
                    HP = kmax * Pc
                    v = torch.cat([t[:Km * Pc], t[HP:HP + Km * Pc]], dim=0)
                else:
                    v = t[:Km * Pc]
            elif 'out_proj.weight' in name:
                v = t[:, :Km * Pc]
            elif any((g in name for g in ('write_gate', 'read_gate', 'lam_gate'))):
                v = t[:Km * r if per_mode_gates else Km]
            elif 'dt_proj.weight' in name or 'dt_bias' in name:
                v = t[:Km * r if per_mode_clock else Km]
            elif any((g in name for g in ('rho_raw', '.theta', 'c_cos', 'c_sin', 'trap_lam'))):
                v = t[:Km]
            elif any((g in name for g in ('v_norm_g', 'v_blend_g', 'out_norm_w'))):
                v = t[:Km] if t.shape[0] == kmax else t[:Km * Pc]
        elif '.ffn.' in name:
            if name.endswith('w_gate.weight') or name.endswith('w_up.weight'):
                v = t[:n_ffn]
            elif name.endswith('w_down.weight'):
                v = t[:, :n_ffn]
            elif name.endswith('act_sq'):
                v = t[:n_ffn]
        out[name] = v.clone()
    return out

def load_sd(blob):
    return {k.removeprefix('_orig_mod.'): v for k, v in blob['model'].items()}

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--save-k', default='')
    ap.add_argument('--save-dir', default='')
    ap.add_argument('--batches', type=int, default=2)
    ap.add_argument('--tiers', default='2,4,7,10,13,17,20,24,28,32')
    ap.add_argument('--all-tiers', action='store_true')
    args = ap.parse_args()
    dev = torch.device('cuda')
    blob = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    cfg = blob['cfg']
    sd = load_sd(blob)
    full = V2LM(cfg)
    missing, unexpected = full.load_state_dict(sd, strict=False)
    bad = [m for m in missing if not m.endswith('.act_sq')]
    if bad or unexpected:
        raise RuntimeError(f'state_dict mismatch: missing={bad} unexpected={unexpected}')
    full = full.to(dev).eval()
    from datainfo import open_val
    val, _info = open_val(vocab_size=int(full.cfg['vocab_size']))
    rows = int(__import__('os').environ.get('EXPORT_CHECK_ROWS', '4'))
    xs = [torch.from_numpy(val[i * rows * 2048:(i + 1) * rows * 2048].astype(np.int64)).view(rows, 2048).to(dev) for i in range(args.batches)]
    mx0 = next((b.mixer for b in full.blocks if hasattr(b, 'mixer')))
    pmg, pmc = (bool(mx0.per_mode_gates), bool(mx0.per_mode_clock))
    Pc = cfg.get('head_dim') or cfg['d_model'] // cfg['k_max']
    save_ks = {int(k) for k in args.save_k.split(',') if k.strip()}
    if save_ks:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    rows, fails = ([], 0)
    tiers = list(range(2, cfg['k_max'] + 1)) if args.all_tiers else sorted({int(k) for k in args.tiers.split(',') if k.strip()} | save_ks)
    for K in tiers:
        n_ffn = ffn_width(cfg, K)
        Km = mixer_k(cfg, K)
        cfg_k = dict(cfg, k_max=Km, head_dim=Pc, d_ff=n_ffn)
        sub = V2LM(cfg_k)
        sub_sd = slice_state(sd, cfg, K, pmg, pmc, Km=Km)
        m2, u2 = sub.load_state_dict(sub_sd, strict=False)
        bad2 = [m for m in m2 if not m.endswith('.act_sq')]
        if bad2 or u2:
            raise RuntimeError(f'K={K}: export state mismatch missing={bad2} unexpected={u2}')
        sub = sub.to(dev).eval()
        bit_all, mad = (True, 0.0)
        for x in xs:
            with torch.autocast('cuda', torch.bfloat16):
                lf = full(x, K).float()
                le = sub(x, Km).float()
            bit_all &= torch.equal(lf, le)
            mad = max(mad, (lf - le).abs().max().item())
        params = sum((p.numel() for p in sub.parameters()))
        rows.append(dict(K=K, K_mixer=Km, bit_exact=bool(bit_all), max_abs_diff=mad, export_params=params, ffn_width=n_ffn))
        print(f'K={K:2d} bit-exact={bit_all!s:5} max|diff|={mad:.3e} export={params / 1000000.0:6.1f}M ffn={n_ffn}', flush=True)
        if not bit_all:
            fails += 1
        if K in save_ks:
            torch.save(dict(cfg=cfg_k, model=sub_sd, step=blob.get('step'), arm=f"{blob.get('arm')}-export-K{K}"), Path(args.save_dir) / f'export_K{K}.pt')
            print(f'   saved export_K{K}.pt', flush=True)
        del sub
    verdict = 'PASS' if fails == 0 else f'FAIL ({fails}/{len(tiers)})'
    print(f'EXPORT CHECK v2 ({len(tiers)} tiers, {args.batches} batches): {verdict}', flush=True)
    Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, verdict=verdict, tiers=tiers, per_mode_gates=pmg, per_mode_clock=pmc, rows=rows), indent=1))
    if fails:
        sys.exit(1)
if __name__ == '__main__':
    main()
