from pathlib import Path
import argparse
import gc
import json
import os
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runners'))
import bench_sym as S
from measure import tensor_bytes
import torch

def count(tree, batch):
    split = tensor_bytes(tree)
    return dict(state_and_kv_bytes_per_sequence=S.state_bytes(tree) // batch, recurrent_state_bytes=split['state_bytes'] // batch, kv_bytes=split['kv_bytes'] // batch, unique_storage_bytes_per_sequence=split['unique_storage_bytes'] // batch)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', default='ours,m2step,m3siso,m3mimo,tfpp')
    ap.add_argument('--tiers', default='T1,T2,T3,T4,T5,T6,T7,T8,T9')
    a = ap.parse_args()
    S.opaque_mamba3()
    from kit_models import TIER_K, _parent, build_random_essh, load_cfg
    import bench_decode_1p5b as H
    res = dict(kit=os.environ.get('ESSH_KIT_VERSION', 'bench_sym'), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, context=2048, batch=1, rows=[], errors=[], note='bytes per sequence at batch one; ESSH h fp32, KV bf16; baselines native cache dtypes')
    with torch.inference_mode():
        for label in [m for m in a.models.split(',') if m]:
            case = None
            try:
                case = S.Case(label, 1, torch.bfloat16)
                state = case.reset()
                res['rows'].append(dict(model=label, params=case.params, **count(state, 1)))
            except Exception:
                res['errors'].append(dict(model=label, detail=traceback.format_exc()[-2000:]))
            finally:
                if case is not None:
                    case.close()
                case = state = None
                gc.collect()
                torch.cuda.empty_cache()
        tiers = [t for t in a.tiers.split(',') if t]
        if tiers:
            H.CFG_1P5B['swa_layers'] = list(S.SWA)
            parent = _parent(load_cfg(), 'cuda')
            for tier in tiers:
                try:
                    net, info = build_random_essh(TIER_K[tier], parent=parent)
                    state = H.init_states_ours(net, 1)
                    res['rows'].append(dict(model='ours_' + tier, params=info['parameters'], **count(state, 1)))
                    if net is not parent:
                        del net
                except Exception:
                    res['errors'].append(dict(model='ours_' + tier, detail=traceback.format_exc()[-2000:]))
                state = None
                gc.collect()
                torch.cuda.empty_cache()
            del parent
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    for r in res['rows']:
        print(f"{r['model']:10s} params={r['params']:>11,d} state+KV/seq={r['state_and_kv_bytes_per_sequence'] / 1000000.0:8.2f} MB")
    if res['errors']:
        print(json.dumps(res['errors'], indent=1)[:4000])
        raise SystemExit(1)
if __name__ == '__main__':
    main()
