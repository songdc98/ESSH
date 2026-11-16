from __future__ import annotations
import argparse, json, sys, time
import os
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'essh'))
from block_v2 import V2LM
from lm_eval import simple_evaluate
from lm_eval.api.model import TemplateLM
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
TASKS = ['lambada_openai', 'hellaswag', 'piqa', 'arc_easy', 'arc_challenge', 'winogrande', 'openbookqa']
TOK = {50304: ('openai-community/gpt2', 50256, 50257), 128256: ('unsloth/Meta-Llama-3.1-8B', 128001, 128256)}

class V2EvalLM(TemplateLM):

    def __init__(self, ckpt: str, batch_size: int=16, max_len: int=2048, device: str='cuda', prefix_eot: bool=True, capacity: int=0):
        super().__init__()
        blob = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.cfg = blob['cfg']
        model = V2LM(self.cfg)
        sd = {k.removeprefix('_orig_mod.'): v for k, v in blob['model'].items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [m for m in missing if not m.endswith('.act_sq')]
        if bad or unexpected:
            raise RuntimeError(f'state mismatch: missing={bad} unexpected={unexpected}')
        self.model = model.to(device).eval()
        self.K = int(capacity) if capacity else int(self.cfg['k_max'])
        self.device_ = torch.device(device)
        self.bs, self.max_len, self.prefix_eot = (batch_size, max_len, prefix_eot)
        from transformers import AutoTokenizer
        repo, self._eot, self.true_vocab = TOK[int(self.cfg['vocab_size'])]
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.n_params = sum((p.numel() for p in model.parameters()))

    @property
    def eot_token_id(self):
        return self._eot

    @property
    def prefix_token_id(self):
        return self._eot

    @property
    def max_length(self):
        return self.max_len

    @property
    def batch_size(self):
        return self.bs

    @property
    def device(self):
        return self.device_

    def tok_encode(self, string: str, **kwargs):
        return self.tok.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens, **kwargs):
        return self.tok.decode(tokens)

    @torch.no_grad()
    def _logprobs(self, seqs: list[list[int]]):
        T = max((len(s) for s in seqs))
        x = torch.full((len(seqs), T - 1), self._eot, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s) - 1] = torch.tensor(s[:-1])
        x = x.to(self.device_)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = self.model(x, self.K)
        return F.log_softmax(logits[..., :self.true_vocab].float(), dim=-1)

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool=False, **kw):
        order = sorted(range(len(requests)), key=lambda i: -(len(requests[i][1]) + len(requests[i][2])))
        res = [None] * len(requests)
        t0 = time.time()
        for b0 in range(0, len(order), self.bs):
            idx = order[b0:b0 + self.bs]
            seqs, conts = ([], [])
            for i in idx:
                _, ctx, cont = requests[i]
                ctx = list(ctx)
                if self.prefix_eot and (not ctx or ctx[0] != self._eot):
                    ctx = [self._eot] + ctx
                full = (ctx + list(cont))[-(self.max_len + 1):]
                seqs.append(full)
                conts.append(len(cont))
            lp = self._logprobs(seqs)
            for j, i in enumerate(idx):
                n, T = (conts[j], len(seqs[j]))
                tgt = torch.tensor(seqs[j][T - n:], device=self.device_)
                pos = torch.arange(T - n - 1, T - 1, device=self.device_)
                row = lp[j, pos]
                ll = row.gather(-1, tgt[:, None]).sum().item()
                greedy = bool((row.argmax(-1) == tgt).all().item())
                res[i] = (ll, greedy)
            if not disable_tqdm and b0 // self.bs % 50 == 0:
                print(f'  ll {b0 + len(idx)}/{len(order)}  {time.time() - t0:.0f}s', flush=True)
        return res

    def loglikelihood_rolling(self, requests, disable_tqdm: bool=False):
        out = []
        for req in requests:
            string, = req.args
            toks = self.tok_encode(string)
            windows = [make_disjoint_window(w) for w in get_rolling_token_windows(token_list=toks, prefix_token=self._eot, max_seq_len=self.max_len, context_len=1)]
            lls = self._loglikelihood_tokens([(None, c, t) for c, t in windows], disable_tqdm=True)
            out.append(sum((ll for ll, _ in lls)))
        return out

    def generate_until(self, requests, disable_tqdm: bool=False):
        raise NotImplementedError('generation tasks are not part of the suite')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--no-prefix-eot', action='store_true')
    ap.add_argument('--capacity', type=int, default=0)
    args = ap.parse_args()
    lm = V2EvalLM(args.ckpt, batch_size=args.batch_size, prefix_eot=not args.no_prefix_eot, capacity=args.capacity)
    print(f"ckpt={args.ckpt} K={lm.K} params={lm.n_params:,} vocab={lm.cfg['vocab_size']}", flush=True)
    t0 = time.time()
    res = simple_evaluate(model=lm, tasks=args.tasks.split(','), num_fewshot=0, limit=args.limit, bootstrap_iters=1000, log_samples=False)
    table = {}
    for task, r in res['results'].items():
        table[task] = {k: v for k, v in r.items() if isinstance(v, (int, float))}
        keys = [k for k in ('acc,none', 'acc_norm,none', 'perplexity,none') if k in r]
        print(f'{task:16s} ' + '  '.join((f"{k.split(',')[0]}={r[k]:.4f}" for k in keys)), flush=True)
    accs = [table[t].get('acc_norm,none' if t in ('hellaswag', 'arc_challenge') else 'acc,none') for t in table]
    print(f'mean over {len(accs)} tasks (acc_norm for hellaswag and arc_challenge, acc otherwise) = {sum(accs) / len(accs):.4f}   ({time.time() - t0:.0f}s)')
    Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, K=lm.K, params=lm.n_params, vocab=lm.cfg['vocab_size'], prefix_eot=not args.no_prefix_eot, limit=args.limit, results=table), indent=1))
if __name__ == '__main__':
    main()
