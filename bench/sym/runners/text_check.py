import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models import ROOT, Decoder, build_case, configure_precision, sha256
from measure import atomic, validation_stream, tokens

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation-weights', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    spec = dict(plan['models'][args.model])
    if args.validation_weights and 'smoke_checkpoint' in spec:
        spec.update(checkpoint=spec['smoke_checkpoint'], step=2, weights='validation only')
    if args.out.exists():
        existing = json.loads(args.out.read_text())
        if existing.get('complete') and existing.get('plan_sha256') == sha256(args.plan) and (existing.get('checkpoint_sha256') == sha256(spec['checkpoint'])):
            return
    configure_precision()
    stream = validation_stream(plan, spec)
    with torch.inference_mode():
        model = build_case(spec, tokens(stream, 0, 64))
        native = Decoder(model)
        compiled = Decoder(model)
        token = torch.zeros(1, device='cuda', dtype=torch.long)
        slot = torch.zeros(1, device='cuda', dtype=torch.long)
        positions = torch.arange(2048, device='cuda')[None, None, None, :]
        mask = positions < 1
        fast = torch.compile(lambda state: compiled.step(token, state, slot, mask), dynamic=False, fullgraph=False)
        warm = compiled.cache(1)
        compiled.reset(0)
        for _ in range(3):
            fast(warm)
        torch.cuda.synchronize()
        del warm
        result = dict(model=args.model, checkpoint_sha256=model.info['checkpoint_sha256'], plan_sha256=sha256(args.plan), source_manifest_sha256=sha256(ROOT / 'source_manifest.json'), weight_source=spec['weights'], validation_sha256=plan['validation'][spec['tokenizer']]['sha256'], gpu=torch.cuda.get_device_name(), criteria={'mean_NLL_absolute_difference': 0.005, 'relative_logit_L2': 0.01}, sequences=[])
        for offset in (0, 4096, 8192):
            ref_cache = native.cache(1)
            test_cache = compiled.cache(1)
            native.reset(0)
            compiled.reset(0)
            ref_nll = []
            test_nll = []
            diff_sq = ref_sq = 0.0
            agree = 0
            for i in range(256):
                token.fill_(int(stream[offset + i]))
                slot.fill_(i)
                mask.copy_(positions <= i)
                target = torch.tensor([int(stream[offset + i + 1])], device='cuda')
                ref = native.step(token, ref_cache, slot, mask).float()
                got = fast(test_cache).float()
                if not torch.isfinite(ref).all() or not torch.isfinite(got).all():
                    raise ArithmeticError('nonfinite language-model output')
                ref_nll.append(F.cross_entropy(ref, target).item())
                test_nll.append(F.cross_entropy(got, target).item())
                diff_sq += (ref - got).square().sum().item()
                ref_sq += ref.square().sum().item()
                agree += int((ref.argmax(-1) == got.argmax(-1)).item())
            nll_ref = float(np.mean(ref_nll))
            nll_test = float(np.mean(test_nll))
            relative = (diff_sq / max(1e-12, ref_sq)) ** 0.5
            result['sequences'].append(dict(offset=offset, tokens=256, native_NLL=nll_ref, compiled_NLL=nll_test, relative_logit_L2=relative, top1_agreement=agree / 256, passed=abs(nll_test - nll_ref) <= 0.005 and relative <= 0.01))
            atomic(args.out, result)
        result['complete'] = True
        result['passed'] = all((row['passed'] for row in result['sequences']))
        atomic(args.out, result)
        print(args.model, result['passed'], [(r['compiled_NLL'] - r['native_NLL'], r['relative_logit_L2']) for r in result['sequences']], flush=True)
if __name__ == '__main__':
    main()
