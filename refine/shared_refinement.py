from __future__ import annotations
import argparse
import json
import math
import random
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import V2LM
MODEL_VOCAB = 50304
BUDGET_KS = [2, 4, 8, 16, 24]

def mmap_batch(stream, idx, B, L, device):
    n = B * (L + 1)
    s = idx * n % (len(stream) - n - 1)
    arr = np.asarray(stream[s:s + n], dtype=np.int64).reshape(B, L + 1)
    t = torch.from_numpy(arr).to(device, non_blocking=True)
    return (t[:, :-1].contiguous(), t[:, 1:].contiguous())

def build_optimizer(model, lr, wd):
    decay, no_decay = ([], [])
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.95), eps=1e-08)

def main() -> None:
    global MODEL_VOCAB
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--objective', choices=['tv', 'kl'], required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--anchor-weight', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=6e-05)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=16)
    ap.add_argument('--seq-len', type=int, default=2048)
    ap.add_argument('--weight-decay', type=float, default=0.1)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=197)
    ap.add_argument('--ks', type=int, nargs='+', default=BUDGET_KS)
    ap.add_argument('--elastic-ffn', action='store_true')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--act-checkpoint', type=int, default=0)
    ap.add_argument('--per-micro-tiers', action='store_true')
    ap.add_argument('--budget-2d', action='store_true')
    args = ap.parse_args()
    import torch.distributed as dist
    WORLD = int(os.environ.get('WORLD_SIZE', '1'))
    RANK = int(os.environ.get('RANK', '0'))
    LRANK = int(os.environ.get('LOCAL_RANK', '0'))
    if WORLD > 1:
        dist.init_process_group('nccl')
        torch.cuda.set_device(LRANK)
        assert args.grad_accum % WORLD == 0, 'grad_accum must be divisible by the world size'
    device = f'cuda:{LRANK}' if WORLD > 1 else 'cuda'
    MAIN = RANK == 0
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'log.jsonl', 'a') if MAIN else open(os.devnull, 'w')
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    model = V2LM(cfg)
    _sd = {k.removeprefix('_orig_mod.'): v for k, v in ck['model'].items()}
    _missing, _unexpected = model.load_state_dict(_sd, strict=False)
    _bad = [m for m in _missing if not m.endswith('.act_sq')]
    if _bad or _unexpected:
        raise RuntimeError(f'state_dict mismatch beyond act_sq: missing={_bad} unexpected={_unexpected}')
    if args.elastic_ffn:
        cfg = dict(cfg, elastic_ffn=True, ffn_frac_exp=1.0)
        for blk in model.blocks:
            blk.elastic_ffn = True
            blk.ffn_frac_exp = 1.0
        for blk in model.blocks:
            blk.k_max = cfg['k_max']
    model.to(device).train()
    if args.act_checkpoint:
        from act_ckpt import apply_act_checkpoint
        apply_act_checkpoint(model, args.act_checkpoint, mode='outside')
    del ck
    opt = build_optimizer(model, args.lr, args.weight_decay)
    rng = random.Random(args.seed + 1)
    rng2 = random.Random(args.seed + 7919)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
    from datainfo import resolve
    _info = resolve(vocab_size=int(cfg.get('vocab_size', MODEL_VOCAB)), data_dir=args.data_dir)
    MODEL_VOCAB = _info['vocab']
    train = np.memmap(_info['train'], dtype=_info['dtype'], mode='r')
    val = np.memmap(_info['val'], dtype=_info['dtype'], mode='r')
    tok_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(f'[ft] objective={args.objective} lam={args.lam} lr={args.lr} steps={args.steps} tokens/step={tok_per_step} total={args.steps * tok_per_step / 1000000.0:.0f}M', flush=True)
    log.write(json.dumps({'event': 'start', 'argv': vars(args), 'cfg': cfg}) + '\n')

    @torch.no_grad()
    def eval_alpha(nb=6):
        model.eval()
        acc = {k: 0.0 for k in args.ks}
        n = 0
        for b in range(nb):
            x, _ = mmap_batch(val, b, 4, args.seq_len, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lt = model(x, capacity=32)
            pt = F.softmax(lt.float(), dim=-1)
            del lt
            for k in acc:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ld = model(x, capacity=k)
                pd = F.softmax(ld.float(), dim=-1)
                acc[k] += torch.minimum(pd, pt).sum(-1).sum().item()
                del ld, pd
            n += x.numel()
            del pt
        model.train()
        return {k: v / n for k, v in acc.items()}
    a0 = eval_alpha()
    print('[ft] alpha before: ' + '  '.join((f'K{k}={v:.4f}' for k, v in a0.items())), flush=True)
    log.write(json.dumps({'event': 'alpha_before', 'alpha': a0}) + '\n')
    log.flush()
    t0 = time.perf_counter()
    for step in range(args.steps):
        w = max(1, int(0.05 * args.steps))
        mult = (step + 1) / w if step < w else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, args.steps - w)))
        for g in opt.param_groups:
            g['lr'] = args.lr * mult
        opt.zero_grad(set_to_none=True)
        if args.per_micro_tiers:
            perm = rng.sample(list(args.ks), len(args.ks))
            Ks = (perm * (args.grad_accum // len(perm) + 1))[:args.grad_accum]
            K = Ks
        else:
            K = rng.choice(args.ks)
            Ks = [K] * args.grad_accum
        Fk = rng2.choice(args.ks) if args.budget_2d else None
        tot = {'ce32': 0.0, 'ceK': 0.0, 'd': 0.0}
        for micro in range(RANK, args.grad_accum, WORLD):
            x, y = mmap_batch(train, step * args.grad_accum + micro, args.batch_size, args.seq_len, device)
            pure = args.anchor_weight == 0.0 and args.lam == 0.0
            if pure:
                l32, teacher = (None, None)
                ce32 = torch.zeros((), device=device)
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    l32 = model(x, capacity=32)
                l32 = l32.float().view(-1, MODEL_VOCAB)
                ce32 = F.cross_entropy(l32, y.view(-1))
                teacher = l32.detach()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lk = model(x, capacity=Ks[micro]) if Fk is None else model(x, capacity=Ks[micro], ffn_capacity=Fk)
            lk = lk.float().view(-1, MODEL_VOCAB)
            ceK = F.cross_entropy(lk, y.view(-1))
            if pure:
                d = torch.zeros((), device=device)
            elif args.objective == 'tv':
                pt = F.softmax(teacher, dim=-1)
                pk = F.softmax(lk, dim=-1)
                d = 1.0 - torch.minimum(pk, pt).sum(-1).mean()
            else:
                d = F.kl_div(F.log_softmax(lk, dim=-1), F.log_softmax(teacher, dim=-1), log_target=True, reduction='batchmean')
            loss = args.anchor_weight * ce32 + ceK + args.lam * d
            (loss / args.grad_accum).backward()
            tot['ce32'] += ce32.item() / args.grad_accum
            tot['ceK'] += ceK.item() / args.grad_accum
            tot['d'] += d.item() / args.grad_accum
            del l32, lk, teacher
        if WORLD > 1:
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            _t = torch.tensor([tot['ce32'], tot['ceK'], tot['d']], device=device, dtype=torch.float64)
            dist.all_reduce(_t, op=dist.ReduceOp.SUM)
            tot = {'ce32': _t[0].item(), 'ceK': _t[1].item(), 'd': _t[2].item()}
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        if not all((math.isfinite(v) for v in tot.values())) or not math.isfinite(gn):
            raise RuntimeError(f'non-finite at step {step}: {tot} gn={gn}')
        opt.step()
        if MAIN and (step % 20 == 0 or step == args.steps - 1 or os.environ.get('FT_LOG_EVERY_STEP')):
            tps = tok_per_step * (step + 1) / (time.perf_counter() - t0)
            rec = {'step': step, 'K': K, 'F': Fk, **{k: round(v, 5) for k, v in tot.items()}, 'gnorm': round(gn, 3), 'tok_per_s': int(tps)}
            print(f'[ft] {rec}', flush=True)
            log.write(json.dumps(rec) + '\n')
            log.flush()
    a1 = eval_alpha()
    print('[ft] alpha after:  ' + '  '.join((f'K{k}={v:.4f}' for k, v in a1.items())))
    print('[ft] delta:        ' + '  '.join((f'K{k}={a1[k] - a0[k]:+.4f}' for k in a1)), flush=True)
    log.write(json.dumps({'event': 'alpha_after', 'alpha': a1, 'delta': {k: a1[k] - a0[k] for k in a1}}) + '\n')
    if MAIN:
        torch.save({'model': model.state_dict(), 'cfg': cfg, 'step': args.steps, 'ft': dict(vars(args), world_size=WORLD)}, out / 'final.pt')
        print(f"[ft] saved -> {out / 'final.pt'}", flush=True)
    if WORLD > 1:
        dist.barrier()
        dist.destroy_process_group()
if __name__ == '__main__':
    main()
