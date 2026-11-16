import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from aggregate import aggregate
ROOT = Path(__file__).resolve().parents[1]
LARGE = ['large_essh_T10', 'm2step', 'm3siso', 'm3mimo', 'tfpp']
TIERS = ['T1', 'T4', 'T7', 'T10']
MODELS = ['joint', 'ffn', 'm3_shared', 'mat_shared', 'mat_native']
GROUPS = ['large_decode', 'large_prefill', 'families', 'matched']

def cells(group, session):
    policies = ('native', 'compiled')
    compact = ['large_essh_' + tier for tier in TIERS[:-1]]
    if group == 'large_decode':
        work = [(m, 'decode', p, [1, 16, 128, 512]) for m, p in itertools.product(LARGE, policies)]
        work += [(m, 'decode', p, [1, 16, 128, 512]) for m, p in itertools.product(compact, policies)]
        if session == 1:
            work += [(m, 'profile', p, [1]) for m, p in itertools.product(LARGE, policies)]
    elif group == 'large_prefill':
        work = [(m, 'prefill', p, [2048, 8192, 32768, 131072]) for m, p in itertools.product(LARGE + compact, policies)]
    elif group == 'families':
        work = []
        for family, tier, policy in itertools.product(MODELS, TIERS, policies):
            model = family + '_' + tier
            work.append((model, 'decode', policy, [1, 128]))
            work.append((model, 'prefill', policy, [2048, 16384]))
    elif group == 'matched':
        work = [('matched_' + m, 'prefill', p, [2048]) for m, p in itertools.product(('essh', 'legacy_mixer', 'mamba3', 'transformer'), policies)]
    else:
        raise ValueError(group)
    random.Random(197 + session).shuffle(work)
    return work

def run_child(command, log, time_limit):
    with log.open('a') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=time_limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 'timeout'

def report_path(directory, model, phase, policy, value, session):
    return directory / f'{model}_{phase}_{policy}_{value}_s{session}.json'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--device', choices=('A100', 'H200', 'B300', 'H100', '5090', '3090'), required=True)
    parser.add_argument('--sessions', default='1,2,3')
    parser.add_argument('--policies', default='native,compiled')
    parser.add_argument('--models', default='')
    parser.add_argument('--values', default='')
    parser.add_argument('--results-root', type=Path, default=ROOT / 'results')
    parser.add_argument('--partial-device', action='store_true')
    parser.add_argument('--plan', type=Path, default=ROOT / 'plan.json')
    parser.add_argument('--list', action='store_true')
    options = parser.parse_args()
    sessions = [int(x) for x in options.sessions.split(',')]
    policies = set(options.policies.split(','))
    models = set(filter(None, options.models.split(',')))
    values = [int(x) for x in filter(None, options.values.split(','))]
    batches = []
    for s in sessions:
        for model, phase, policy, vals in cells(options.group, s):
            if policy not in policies or (models and model not in models):
                continue
            vals = [v for v in vals if not values or v in values]
            if vals:
                batches.append((s, (model, phase, policy, vals)))
    known = {c[0] for s in sessions for c in cells(options.group, s)}
    for s in sessions:
        phase, inputs = ('prefill', [2048, 8192, 32768, 131072]) if options.group == 'large_prefill' else ('decode', [1, 16, 128, 512])
        extra = [(m, phase, p, inputs) for m in sorted(models - known) for p in ('native', 'compiled') if p in policies]
        random.Random(197 + s).shuffle(extra)
        for model, phase, policy, vals in extra:
            vals = [v for v in vals if not values or v in values]
            if vals:
                batches.append((s, (model, phase, policy, vals)))
    if options.list:
        print(json.dumps({'group': options.group, 'rows': sum((len(c[3]) for _, c in batches))}))
        return
    out = options.results_root / options.device / options.group
    out.mkdir(parents=True, exist_ok=True)
    logs = options.results_root / options.device / 'logs' / options.group
    logs.mkdir(parents=True, exist_ok=True)
    summary = {'group': options.group, 'device': options.device, 'attempts': []}
    plans = json.loads(options.plan.read_text())
    plan_hash = hashlib.sha256(options.plan.read_bytes()).hexdigest()
    source_hash = hashlib.sha256((ROOT / 'source_manifest.json').read_bytes()).hexdigest()
    waiting = {}
    for session, (model, phase, policy, values) in batches:
        spec = plans['models'][model]
        if 'checkpoint' in spec:
            checkpoint = spec['checkpoint']
            if 'selected_lr' in spec:
                selected = Path(plans['selected_lr_file'])
                if not selected.exists():
                    waiting[model] = str(selected)
                    continue
                lr = json.loads(selected.read_text())[spec['selected_lr']]['lr']
                checkpoint = checkpoint.format(lr=format(lr, 'g'))
            if not Path(checkpoint).exists():
                waiting[model] = checkpoint
                continue
        remaining = []
        for v in values:
            path = report_path(out, model, phase, policy, v, session)
            prior = json.loads(path.read_text()) if path.exists() else {}
            if prior and (prior['design']['source_manifest_sha256'] != source_hash or prior['design']['plan_sha256'] != plan_hash):
                raise RuntimeError(f'Previous result has different sources or protocol: {path}')
            if prior.get('status') not in ('ok', 'OOM', 'numerical_check_failed'):
                remaining.append(v)
        if not remaining:
            continue
        command = [sys.executable, str(ROOT / 'runners/measure.py'), '--plan', str(options.plan), '--model', model, '--phase', phase, '--policy', policy, '--session', str(session), '--device', options.device, '--out-dir', str(out), '--values', ','.join(map(str, remaining))]
        if options.partial_device:
            command.insert(-2, '--partial-device')
        log = logs / f'{model}_{phase}_{policy}_s{session}.log'
        began = time.time()
        status = run_child(command, log, 3600)
        if status != 0 and len(remaining) > 1:
            for v in remaining:
                if not report_path(out, model, phase, policy, v, session).exists():
                    run_child([*command[:-1], str(v)], log, 1800)
        for v in remaining:
            path = report_path(out, model, phase, policy, v, session)
            if not path.exists():
                diagnostic = dict(status='runner_error', reportable=False, detail=log.read_text(errors='replace')[-2000:], design=dict(model=model, phase=phase, policy=policy, value=v, session=session, device=options.device, smoke=False, checkpoint_sha256=None, plan_sha256=plan_hash, source_manifest_sha256=source_hash))
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(diagnostic, indent=2))
                temporary.replace(path)
        summary['attempts'].append(dict(model=model, phase=phase, policy=policy, session=session, values=remaining, initial_exit=status, seconds=time.time() - began))
        temp = out / 'run_state.tmp'
        temp.write_text(json.dumps(summary, indent=2))
        temp.replace(out / 'run_state.json')
    statuses = Counter()
    missing = []
    flagged = set()
    for session, (model, phase, policy, values) in batches:
        for value in values:
            path = report_path(out, model, phase, policy, value, session)
            if path.exists():
                record = json.loads(path.read_text())
                statuses[record['status']] += 1
                if record['status'] == 'numerical_check_failed' and phase == 'decode':
                    flagged.add(model)
            else:
                missing.append(path.stem)
    text_checks = {}
    for model in sorted(flagged):
        if plans['models'][model]['implementation'] not in ('essh', 'mat', 'hybrid_m3'):
            continue
        target = out / 'text_checks' / (model + '.json')
        command = [sys.executable, str(ROOT / 'runners/text_check.py'), '--plan', str(options.plan), '--model', model, '--out', str(target)]
        rc = run_child(command, logs / (model + '_text_check.log'), 1800)
        text_checks[model] = {'exit': rc, 'result': str(target)}
    summary.update(statuses=dict(statuses), missing=missing, waiting_for_weights=waiting, text_checks=text_checks, excluded_rows=statuses['numerical_check_failed'] + statuses['OOM'], complete=not missing and set(statuses).issubset({'ok', 'OOM', 'numerical_check_failed'}) and all((c['exit'] == 0 for c in text_checks.values())))
    temp = out / 'summary.tmp'
    temp.write_text(json.dumps(summary, indent=2))
    temp.replace(out / 'summary.json')
    aggregate(out)
    if not summary['complete']:
        raise SystemExit('Some benchmark cells need attention; see the summary and per-model logs.')
if __name__ == '__main__':
    main()
