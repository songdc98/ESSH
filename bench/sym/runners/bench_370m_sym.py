from pathlib import Path
import argparse
import gc
import json
import os
import random
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runners'))
import bench_sym as S
torch, H = (S.torch, S.H)
import torch.nn as nn
from decode_fused import FusedV2Decoder
from block_v2 import RMSNorm, mixer_k
from sym_ffn import merge_ffns
CFG370 = json.loads((ROOT / 'config/cfg370.json').read_text())
CFG370 = dict(CFG370, head_dim=CFG370.get('head_dim') or CFG370['d_model'] // CFG370['k_max'])
VOCAB = int(CFG370['vocab_size'])
ESSH_CAPS = [2, 4, 7, 10, 13, 17, 20, 24, 28, 32]
COMP_CAPS = [2, 4, 7, 10, 13, 17, 20, 24, 28, 32]
KNOWN_PARAMS = {('essh', 2): 92144664, ('essh', 10): 185254998, ('essh', 20): 274275867, ('essh', 32): 370866144, ('ffnonly', 2): 124860384, ('ffnonly', 32): 370866144, ('matmamba', 2): 83314240, ('matmamba', 10): 159747904, ('matmamba', 20): 255289984, ('matmamba', 32): 369940480, ('matformer', 2): 130899328, ('matformer', 32): 365550976}

def build_essh(cap, ffn_only):
    H.CFG_1P5B = CFG370
    km = CFG370['k_max'] if ffn_only else mixer_k(CFG370, cap)
    n_ffn = H.ffn_width(CFG370, cap)
    cfg = dict(CFG370, k_max=km, d_ff=n_ffn)
    torch.manual_seed(1234)
    model = H.V2LM(cfg).to(device='cuda', dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    H._randomize_spectral(model)
    return (model, km, n_ffn)

def build_matformer(cap):
    d, nl, dff_full = (896, 22, 4224)
    w = dff_full if cap >= 32 else max(64, int(dff_full * cap / 32) // 64 * 64)
    torch.manual_seed(1234)
    model = H.TFPP(vocab=VOCAB, d=d, n_layers=nl, n_heads=d // 64, d_ff=w).to(device='cuda', dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return (model, w)

def build_matmamba(cap):
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated

    def shrink(m, nh):
        d, p, ds, g = (m.d_model, m.headdim, m.d_state, m.ngroups)
        d_i = nh * p
        dev, dt = (m.in_proj.weight.device, m.in_proj.weight.dtype)
        m.nheads, m.d_inner, m.d_ssm = (nh, d_i, d_i)
        m.in_proj = nn.Linear(d, 2 * d_i + 2 * g * ds + nh, bias=False, device=dev, dtype=dt)
        cd = d_i + 2 * g * ds
        m.conv1d = nn.Conv1d(cd, cd, bias=True, kernel_size=m.d_conv, groups=cd, padding=m.d_conv - 1, device=dev, dtype=dt)
        m.dt_bias = nn.Parameter(torch.ones(nh, device=dev, dtype=dt) * 0.05)
        m.A_log = nn.Parameter(torch.log(torch.arange(1, nh + 1, device=dev, dtype=torch.float32)).to(dt))
        m.D = nn.Parameter(torch.ones(nh, device=dev, dtype=dt))
        m.norm = RMSNormGated(d_i, eps=1e-05, norm_before_gate=m.norm_before_gate, group_size=d_i // g, device=dev, dtype=dt)
        m.out_proj = nn.Linear(d_i, d, bias=False, device=dev, dtype=dt)

    class M2NF(nn.Module):

        def __init__(self, vocab, d, n_layers, c, headdim):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList()
            for i in range(n_layers):
                blk = nn.Module()
                blk.norm1 = RMSNorm(d)
                blk.norm2 = nn.Identity()
                blk.ffn = nn.Identity()
                blk.mixer = Mamba2(d_model=d, d_state=128, expand=2, headdim=headdim, ngroups=1, layer_idx=i, device='cuda', dtype=torch.bfloat16)
                if c < 32:
                    shrink(blk.mixer, 2 * d // headdim * c // 32)
                self.blocks.append(blk)
            self.norm_f = RMSNorm(d)
            self.head = nn.Linear(d, vocab, bias=False)
            self.head.weight = self.emb.weight
    torch.manual_seed(1234)
    model = M2NF(VOCAB, 1024, 48, cap, 32).to(device='cuda').eval()
    H._cast_shell_bf16(model)
    for p in model.parameters():
        p.requires_grad_(False)
    return model

class Case370:

    def __init__(self, family, cap, batch):
        self.family, self.cap, self.batch = (family, cap, batch)
        self.decoder = None
        self.merged_blocks = 0
        info = {}
        if family in ('essh', 'ffnonly'):
            self.model, km, n_ffn = build_essh(cap, family == 'ffnonly')
            self.decoder = FusedV2Decoder(self.model, km)
            self.slot = torch.zeros(1, device='cuda', dtype=torch.long)
            info = dict(k_channels=km, ffn_width=n_ffn)
        elif family == 'matformer':
            self.model, w = build_matformer(cap)
            self.merged_blocks = merge_ffns(self.model)
            info = dict(ffn_width=w)
        elif family == 'matmamba':
            self.model = build_matmamba(cap)
            info = dict(heads=2 * 1024 // 32 * cap // 32 if cap < 32 else 64)
        else:
            raise ValueError(family)
        self.params = sum((p.numel() for p in self.model.parameters()))
        want = KNOWN_PARAMS.get((family, cap))
        if want and self.params != want:
            raise RuntimeError(f'{family} cap {cap}: {self.params} parameters, recorded {want}')
        self.info = info
        self.tok = torch.randint(0, VOCAB, (batch,), device='cuda')

    def fresh(self):
        m, B = (self.model, self.batch)
        if self.decoder is not None:
            self.decoder.resync(2048)
            return H.init_states_ours(m, B)
        if self.family == 'matformer':
            return H.init_caches_tfpp(m, B, 2048)
        return [list(b.mixer.allocate_inference_cache(B, 1)) for b in m.blocks]

    def native(self, states):
        if self.decoder is not None:
            return self.decoder.step(self.tok, states, self.slot, None)
        if self.family == 'matformer':
            return H.tfpp_step(self.model, states, self.tok, 2048)
        x = self.model.emb(self.tok)
        for blk, st in zip(self.model.blocks, states):
            x = x + blk.mixer.step(blk.norm1(x).unsqueeze(1), *st)[0].squeeze(1)
        return self.model.head(self.model.norm_f(x))

    def close(self):
        self.model = self.decoder = None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', choices=['A100', 'H200', 'B300', 'H100', '5090', '3090'], default='A100')
    ap.add_argument('--partial-device', action='store_true')
    ap.add_argument('--families', default='essh,ffnonly,matformer,matmamba')
    ap.add_argument('--essh-caps', default=','.join(map(str, ESSH_CAPS)))
    ap.add_argument('--comp-caps', default=','.join(map(str, COMP_CAPS)))
    ap.add_argument('--batches', default='1')
    ap.add_argument('--big-batch', default='128')
    ap.add_argument('--policies', default='compiled,native')
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--no-profile', action='store_true')
    ap.add_argument('--native-all', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    S.opaque_mamba3()
    dev = torch.cuda.get_device_properties(0)
    if a.device not in dev.name:
        raise RuntimeError(f'--device {a.device} but the visible GPU is {dev.name}')
    fams = [f for f in a.families.split(',') if f]
    work = []
    for f in fams:
        caps = [int(c) for c in (a.essh_caps if f in ('essh', 'ffnonly') else a.comp_caps).split(',') if c]
        if f == 'ffnonly':
            caps = [c for c in caps if c != 32]
        key_caps = {'essh': {2, 10, 20, 32}, 'ffnonly': {2, 10, 20}, 'matformer': {2, 10, 20, 32}, 'matmamba': {2, 10, 20, 32}}[f]
        for c in caps:
            for b in [int(x) for x in a.batches.split(',') if x]:
                for p in a.policies.split(','):
                    if p == 'native' and c not in key_caps and (not a.native_all):
                        continue
                    work.append((f, c, b, p))
            big = [int(x) for x in a.big_batch.split(',') if x]
            if c in key_caps:
                for b in big:
                    work.append((f, c, b, 'compiled'))
    random.Random(1111 + a.session).shuffle(work)
    result = dict(session=a.session, gpu=dev.name, gpu_memory_gib=dev.total_memory / 2 ** 30, sms=dev.multi_processor_count, capability=list(torch.cuda.get_device_capability(0)), torch=torch.__version__, cuda=torch.version.cuda, host=os.uname().nodename, context=2048, warmup=a.warmup, iters=a.iters, work_order=work, partial_device=a.partial_device, cfg370=CFG370, rows=[], errors=[], compile_policy='torch.compile(default mode, dynamic=False, fullgraph=False) on the whole step for every model; CUDA graph replay; native policy also timed', ffn_layout='MatFormer: one merged gate/up GEMM (MergedFFN), the ESSH decoder layout; MatMamba has no FFN', cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(), packages=S.package_versions(), driver=S.nvidia_driver(), weights='random, seed 1234 (shape benchmark)', script='bench_370m_sym.py (bench_final_1111)')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if a.resume and a.out.exists():
        prior = json.loads(a.out.read_text())
        if prior.get('session') != a.session or prior.get('gpu') != dev.name:
            raise RuntimeError(f'{a.out} belongs to another session/device')
        done = {(r['family'], r['cap'], r['batch'], r['policy']): r for r in prior['rows'] if r.get('status') in ('ok', 'OOM')}
        result['rows'] = list(done.values())
    S.atomic_json(a.out, result)
    with torch.inference_mode():
        for fam, cap, batch, policy in work:
            if (fam, cap, batch, policy) in done:
                continue
            case = state = fn = call = out = None
            row = dict(family=fam, cap=cap, batch=batch, policy=policy)
            try:
                torch.cuda.reset_peak_memory_stats()
                case = Case370(fam, cap, batch)
                row.update(params=case.params, merged_ffn_blocks=case.merged_blocks, **case.info, weight_bytes=sum((p.numel() * p.element_size() for p in case.model.parameters())))
                state = case.fresh()
                row['state_and_kv_bytes_per_sequence'] = S.state_bytes(state) // batch
                fn = torch.compile(case.native, dynamic=False, fullgraph=False) if policy == 'compiled' else case.native
                call = lambda: fn(state)
                for _ in range(3):
                    call()
                torch.cuda.synchronize()
                row['eager'] = H.time_events(call, a.warmup, a.iters)
                row['graph'] = H.time_events_graph(call, a.warmup, a.iters)
                if not a.no_profile and batch == 1:
                    row['profile'] = S.kernel_profile(call)
                out = call()
                if out.shape[0] != batch or not torch.isfinite(out).all():
                    raise RuntimeError('invalid decode output')
                row.update(status='ok', peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            except torch.OutOfMemoryError as exc:
                row.update(status='OOM', detail=str(exc)[:1000])
            except Exception:
                row.update(status='error', detail=traceback.format_exc()[-3000:])
                result['errors'].append(row)
            finally:
                if case is not None:
                    case.close()
                case = state = fn = call = out = None
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
            result['rows'].append(row)
            S.atomic_json(a.out, result)
            g = row.get('graph', {}).get('median_ms')
            print(json.dumps({k: row.get(k) for k in ('family', 'cap', 'batch', 'policy', 'params', 'status')} | {'graph_ms': g}), flush=True)
    finished = {(r['family'], r['cap'], r['batch'], r['policy']) for r in result['rows'] if r.get('status') in ('ok', 'OOM')}
    result['complete'] = finished >= set(work) and (not result['errors'])
    S.atomic_json(a.out, result)
    if not result['complete']:
        raise SystemExit(1)
if __name__ == '__main__':
    main()
