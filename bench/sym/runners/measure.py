import argparse
from collections import Counter
import fcntl
import gc
import json
import importlib.metadata
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import numpy as np
import torch
from models import ROOT, H, Decoder, SWABlock, build_case, configure_precision, sha256

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)

def device_metadata(expected, smoke, partial=False):
    props = torch.cuda.get_device_properties(0)
    if expected.upper() not in props.name.upper():
        raise ValueError(f'Requested {expected}, received {props.name}')
    formal = not smoke and (not partial)
    if formal and expected == 'A100' and (props.total_memory < 75 * 2 ** 30 or props.multi_processor_count != 108):
        raise ValueError(f'Formal A100 sessions need one full 80 GB SXM GPU, found {props}')
    if formal and expected in ('H200', 'B300'):
        need = {'H200': 130, 'B300': 250}[expected]
        if 'MIG' in props.name.upper() or props.total_memory < need * 2 ** 30:
            raise ValueError(f'Formal {expected} sessions need one full GPU (>= {need} GiB, no MIG), found {props}')
    uuid = str(props.uuid)
    if not uuid.startswith('GPU-'):
        uuid = 'GPU-' + uuid
    peers, clocks, smi_error = ([], '', None)
    try:
        proc = subprocess.run(['nvidia-smi', '-i', uuid, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        peers = [int(p) for p in proc.stdout.splitlines() if p.strip().isdigit() and int(p) != os.getpid()]
        clocks = subprocess.run(['nvidia-smi', '-i', uuid, '--query-gpu=driver_version,clocks.sm,clocks.mem,power.limit,temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        smi_error = str(error)[-300:]
        if formal:
            raise
    warmup_only = os.environ.get('KIT_WARMUP_ONLY') == '1'
    if peers and formal and (not warmup_only):
        raise RuntimeError(f'Another compute process is using the timing GPU: {peers}')
    return dict(gpu=props.name, uuid=uuid, memory_bytes=props.total_memory, sms=props.multi_processor_count, torch=str(torch.__version__), cuda=torch.version.cuda, peers=peers, host=socket.gethostname(), clocks_and_driver=clocks, slurm_job=os.environ.get('SLURM_JOB_ID'), capability=list(torch.cuda.get_device_capability(0)), partial_device=bool(partial), nvidia_smi_error=smi_error, cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(), kit=os.environ.get('ESSH_KIT_VERSION', 'bench_sym'), warmup_only=warmup_only)

def validation_stream(plan, spec):
    info = plan['validation'][spec['tokenizer']]
    path = Path(os.environ.get(info['override_env'], info['file']))
    if sha256(path) != info['sha256']:
        raise ValueError(f'Unexpected validation file {path}')
    return np.memmap(path, mode='r', dtype=info['dtype'])

def tokens(stream, session, length, batch=1):
    start = session * 149173 % (len(stream) - length * batch)
    data = np.array(stream[start:start + length * batch], dtype=np.int64).reshape(batch, length)
    return torch.from_numpy(data).cuda()

def tensor_bytes(tree, kind='state'):
    counts = Counter()
    allocations = {}

    def collect(value, label):
        if torch.is_tensor(value):
            counts[label] += value.numel() * value.element_size()
            storage = value.untyped_storage()
            allocations[value.device, storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(item, 'kv' if key in ('k', 'v') else label)
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item, label)
    collect(tree, kind)
    return dict(state_bytes=counts['state'], kv_bytes=counts['kv'], unique_storage_bytes=sum(allocations.values()))

def populate_steady_cache(tree, seed=919):
    generator = torch.Generator(device='cuda').manual_seed(seed)

    def fill(node):
        if torch.is_tensor(node):
            if node.is_floating_point():
                node.normal_(mean=0.0, std=0.1, generator=generator)
        elif isinstance(node, dict):
            for child in node.values():
                fill(child)
        elif isinstance(node, (tuple, list)):
            for child in node:
                fill(child)
    fill(tree)

def compile_policy(function, policy):
    return torch.compile(function, dynamic=False, fullgraph=False) if policy == 'compiled' else function

def select_positions(output):
    length = output.shape[1]
    positions = [0, length // 2, length - 1]
    return output[:, positions, :].float()

def prefix_check(model, decoder, sequence):
    cache = decoder.cache(1)
    decoder.reset(0)
    with torch.autocast('cuda', torch.bfloat16):
        reference = model.forward(sequence).float()
    with torch.autocast('cuda', enabled=False):
        outputs = []
        positions = torch.arange(2048, device='cuda').view(1, 1, 1, -1)
        for position in range(sequence.shape[1]):
            slot = torch.tensor([position], device='cuda', dtype=torch.long)
            mask = positions <= position
            outputs.append(decoder.step(sequence[:, position].contiguous(), cache, slot, mask, position).float())
    observed = torch.stack(outputs, 1)
    relative = ((observed - reference).norm() / reference.norm().clamp_min(1e-08)).item()
    return relative

def check_hybrid_prompt_handoff(model, decoder, sequence):
    from mamba_ssm.utils.generation import InferenceParams
    length = 2048
    caches = decoder.cache(1)
    request = InferenceParams(max_seqlen=sequence.shape[1], max_batch_size=1)
    prompt = sequence[:, :length]
    with torch.autocast('cuda', torch.bfloat16):
        reference = model.forward(sequence)[:, length:].float()
        hidden = model.network.emb(prompt)
        for i, (block, cache) in enumerate(zip(model.network.blocks, caches)):
            h = block.norm1(hidden)
            if isinstance(block, SWABlock):
                qkv = block.qkv(h).view(1, length, 3, block.n_heads, block.hd)
                _, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                cache['k'].copy_(block._rope(key))
                cache['v'].copy_(value)
                hidden = block(hidden, capacity=None)
            else:
                block.mixer.layer_idx = i
                request.key_value_memory_dict[i] = cache
                hidden = hidden + block.mixer(h, inference_params=request)
                if hasattr(block, 'ffn'):
                    hidden = hidden + block.ffn(block.norm2(hidden))
    with torch.autocast('cuda', enabled=False):
        decoder.reset(length)
        outputs = []
        for t in range(length, sequence.shape[1]):
            slot = torch.tensor([t % length], dtype=torch.long, device='cuda')
            outputs.append(decoder.step(sequence[:, t].contiguous(), caches, slot, None, t).float())
    observed = torch.stack(outputs, 1)
    return ((observed - reference).norm() / reference.norm().clamp_min(1e-08)).item()

def compiled_decode_check(decoder, token):
    import copy
    slot = torch.zeros(1, dtype=torch.long, device='cuda')
    function = torch.compile(lambda st: decoder.step(token, st, slot), dynamic=False, fullgraph=False)
    warm = decoder.cache(1)
    decoder.reset(2048)
    for _ in range(3):
        function(warm)
    torch.cuda.synchronize()
    del warm
    errors = {}
    for condition in ('initial', 'nonzero'):
        state = decoder.cache(1)
        if condition == 'nonzero':
            populate_steady_cache(state)
        second = copy.deepcopy(state)
        decoder.reset(2048)
        with torch.autocast('cuda', enabled=False):
            expected = decoder.step(token, state, slot).float()
            decoder.reset(2048)
            observed = function(second).float()
        errors['compiled_native_' + condition] = ((observed - expected).norm() / expected.norm().clamp_min(1e-08)).item()
    return errors

def prefill_fp32_check(model, input_ids, policy):
    import copy as _copy
    twin = _copy.deepcopy(model.network).float().eval().requires_grad_(False)
    try:
        with torch.no_grad():
            reference = select_positions(twin(input_ids))
            output = select_positions(compile_policy(twin.forward, policy)(input_ids))
        return ((output - reference).norm() / reference.norm().clamp_min(1e-08)).item()
    finally:
        del twin
        torch._dynamo.reset()
        torch.cuda.empty_cache()

def prefill_row(model, input_ids, policy, smoke):
    sequence_length = input_ids.shape[1]
    warmup, repetitions = (1, 1) if smoke else (3, 5)
    with torch.autocast('cuda', torch.bfloat16):
        reference = select_positions(model.forward(input_ids))
        function = compile_policy(model.forward, policy)
        output = function(input_ids)
        if output.shape != (1, sequence_length, model.vocabulary):
            raise ValueError(f'Unexpected prefill output shape {output.shape}')
        sample = select_positions(output)
        relative = ((sample - reference).norm() / reference.norm().clamp_min(1e-08)).item()
        if not np.isfinite(relative):
            raise ValueError('Nonfinite selected-position logits')
        del output, sample, reference
        for _ in range(warmup):
            function(input_ids)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(repetitions):
            start = time.perf_counter()
            function(input_ids)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
    median = statistics.median(samples)
    return dict(length=sequence_length, batch=1, samples_ms=samples, median_ms=median, ktokens_per_second=sequence_length / median, steady_baseline_bytes=base, steady_peak_bytes=torch.cuda.max_memory_allocated(), validation_relative_l2=relative, output_contract='synchronized forward returning all positions and the full vocabulary')

def run_profile(call, steps, path):
    from torch.profiler import ProfilerActivity, profile
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError('CUDA profiler activity unavailable')
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            call()
        torch.cuda.synchronize()
    temp = path.with_suffix('.trace.tmp')
    try:
        prof.export_chrome_trace(str(temp))
        events = json.loads(temp.read_text())['traceEvents']
        kernels = Counter((e.get('name', '') for e in events if e.get('ph') == 'X' and e.get('cat') == 'kernel'))
        copies = Counter((e.get('name', '') for e in events if e.get('ph') == 'X' and e.get('cat') in ('gpu_memcpy', 'gpu_memset')))
    finally:
        temp.unlink(missing_ok=True)
    if not kernels:
        raise RuntimeError('Profiler returned no CUDA kernel events')
    return dict(steps=steps, kernels_per_step=sum(kernels.values()) / steps, memory_operations_per_step=sum(copies.values()) / steps, kernel_counts=dict(kernels), memory_operation_counts=dict(copies), execution='warmed single-token callable outside graph replay')

def decode_row(model, decoder, token_ids, batch, policy, phase, smoke, out):
    state = decoder.cache(batch)
    populate_steady_cache(state)
    memory = tensor_bytes(state)
    slot = torch.zeros(1, dtype=torch.long, device='cuda')
    decoder.reset(2048)
    native = lambda: decoder.step(token_ids, state, slot)
    function = compile_policy(native, policy)
    with torch.autocast('cuda', enabled=False):
        for _ in range(3):
            output = function()
        if output.shape != (batch, model.vocabulary) or not torch.isfinite(output).all():
            raise ValueError('Invalid whole-model decode output')
        del output
        torch.cuda.synchronize()
        row = dict(batch=batch, context=2048, **memory)
        row['persistent_bytes_per_sequence'] = memory['unique_storage_bytes'] // batch
        if phase == 'profile':
            row.update(run_profile(function, 2 if smoke else 20, out))
        else:
            warmup, iterations = (3, 5) if smoke else (50, 200)
            row['without_graph'] = H.time_events(function, warmup, iterations)
            row['graph'] = H.time_events_graph(function, warmup, iterations)
            row['ktokens_per_second'] = batch / row['graph']['median_ms']
    return row

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--phase', choices=('decode', 'prefill', 'profile'), required=True)
    parser.add_argument('--policy', choices=('native', 'compiled'), required=True)
    parser.add_argument('--session', type=int, required=True)
    parser.add_argument('--device', choices=('A100', 'H200', 'B300', 'H100', '5090', '3090'), required=True)
    parser.add_argument('--values', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--validation-weights', action='store_true')
    parser.add_argument('--partial-device', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    spec = dict(plan['models'][args.model])
    if 'selected_lr' in spec:
        chosen = json.loads(Path(plan['selected_lr_file']).read_text())[spec['selected_lr']]
        spec['checkpoint'] = spec['checkpoint'].format(lr=format(chosen['lr'], 'g'))
    if args.validation_weights and (not args.smoke):
        parser.error('--validation-weights is limited to functional checks')
    if args.validation_weights and 'smoke_checkpoint' in spec:
        spec = dict(spec, checkpoint=spec['smoke_checkpoint'], step=2, weights='validation only')
    configure_precision()
    metadata = device_metadata(args.device, args.smoke, args.partial_device)
    for package in ('triton', 'mamba-ssm', 'causal-conv1d', 'nvidia-cutlass-dsl', 'tilelang', 'quack-kernels', 'apache-tvm-ffi', 'cuda-python', 'cuda-bindings', 'nvidia-cutlass-dsl-libs-cu12', 'nvidia-cutlass-dsl-libs-cu13'):
        try:
            metadata[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metadata[package] = 'source checkout or unavailable as a distribution'
    stream = validation_stream(plan, spec)
    sample = tokens(stream, args.session, 64)
    values = list(map(int, args.values.split(',')))
    random.Random(4199 + args.session).shuffle(values)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    errors = 0
    with torch.inference_mode():
        model = build_case(spec, sample)
        model.info['weight_bytes'] = sum((p.numel() * p.element_size() for p in model.network.parameters()))
        dtypes = Counter()
        for parameter in model.network.parameters():
            dtypes[str(parameter.dtype)] += parameter.numel()
        model.info['dtype_counts'] = dict(dtypes)
        decoder = Decoder(model) if args.phase != 'prefill' else None
        validation = {}
        if decoder:
            validation['sequence_step_relative_l2'] = prefix_check(model, decoder, sample[:, :8])
            if model.implementation in ('hybrid_m3', 'mat'):
                validation['prompt_handoff_relative_l2'] = check_hybrid_prompt_handoff(model, decoder, tokens(stream, args.session, 2052))
            if args.policy == 'compiled':
                validation.update(compiled_decode_check(decoder, sample[:, 0]))
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        metadata['validation'] = validation
        bad = {k: v for k, v in validation.items() if not np.isfinite(v) or v > (0.01 if k.startswith('compiled_native_') else 0.03)}
        for value in values:
            key = f'{args.model}_{args.phase}_{args.policy}_{value}_s{args.session}'
            path = args.out_dir / (key + '.json')
            design = dict(model=args.model, phase=args.phase, policy=args.policy, value=value, session=args.session, smoke=args.smoke, device=args.device, plan_sha256=sha256(args.plan), source_manifest_sha256=sha256(ROOT / 'source_manifest.json'), checkpoint_sha256=model.info.get('checkpoint_sha256'))
            with path.with_suffix('.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.exists():
                    prior = json.loads(path.read_text())
                    prior_design = dict(prior['design'])
                    if prior['status'] == 'runner_error' and prior_design.get('checkpoint_sha256') is None:
                        prior_design['checkpoint_sha256'] = design['checkpoint_sha256']
                    if prior_design != design:
                        raise ValueError(f'Protocol or checkpoint changed for {path}')
                    if prior['status'] in ('ok', 'OOM'):
                        continue
                row = dict(design=design, meta=metadata, model=model.info, reportable=not args.smoke and (not args.partial_device))
                if path.exists():
                    row['previous_attempts'] = prior.get('previous_attempts', []) + [{'status': prior.get('status'), 'detail': prior.get('detail', '')}]
                try:
                    case_checks = dict(bad)
                    torch.cuda.empty_cache()
                    if args.phase == 'prefill':
                        row['measurement'] = prefill_row(model, tokens(stream, args.session, value), args.policy, args.smoke)
                        relative = row['measurement']['validation_relative_l2']
                        if relative > 0.02:
                            try:
                                fp32_rel = prefill_fp32_check(model, tokens(stream, args.session, 1024), args.policy)
                            except Exception as exc:
                                fp32_rel = None
                                row['measurement']['fp32_functional_error'] = repr(exc)[:500]
                            row['measurement']['fp32_functional_relative_l2'] = fp32_rel
                            if not (fp32_rel is not None and fp32_rel <= 0.001 and (relative <= 0.1)):
                                case_checks['prefill_relative_l2'] = relative
                                case_checks['prefill_fp32_relative_l2'] = fp32_rel
                    else:
                        tok = tokens(stream, args.session, 1, value).flatten()
                        row['measurement'] = decode_row(model, decoder, tok, value, args.policy, args.phase, args.smoke, path)
                    row['status'] = 'numerical_check_failed' if case_checks else 'ok'
                    if case_checks:
                        row.update(reportable=False, detail=str(case_checks))
                        errors += 1
                except torch.OutOfMemoryError as error:
                    row.update(status='OOM', detail=str(error))
                    errors += int(args.smoke)
                except Exception:
                    row.update(status='error', detail=traceback.format_exc())
                    errors += 1
                atomic(path, row)
                print(key, row['status'], row.get('detail', '')[-450:], flush=True)
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
    if errors:
        raise SystemExit(1)
if __name__ == '__main__':
    main()
