from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics

def aggregate(directory):
    grouped = defaultdict(list)
    for path in directory.glob('*.json'):
        j = json.loads(path.read_text())
        if 'design' not in j or j['design']['smoke']:
            continue
        d = j['design']
        grouped[d['model'], d['phase'], d['policy'], d['value']].append(j)
    records = []
    for (model, phase, policy, value), rows in sorted(grouped.items()):
        states = Counter((r['status'] for r in rows))
        expected = {1} if phase == 'profile' else {1, 2, 3}
        complete = set((r['design']['session'] for r in rows)) == expected
        hashes = set((r['design']['checkpoint_sha256'] for r in rows))
        protocols = {(r['design']['plan_sha256'], r['design']['source_manifest_sha256']) for r in rows}
        valid = complete and len(hashes) == len(protocols) == 1 and all((r['status'] == 'ok' and r['reportable'] for r in rows))
        record = dict(model=model, phase=phase, policy=policy, value=value, sessions=len(rows), status='verified' if valid else str(dict(states)), median_ms='', ktokens_per_second='', peak_bytes='', persistent_bytes_per_sequence='', compute_kernels_per_step='')
        if valid:
            samples = [r['measurement'] for r in rows]
            median = lambda k: statistics.median((s[k] for s in samples))
            if phase == 'decode':
                record['median_ms'] = statistics.median((s['graph']['median_ms'] for s in samples))
                record['ktokens_per_second'] = value / record['median_ms']
                record['persistent_bytes_per_sequence'] = median('persistent_bytes_per_sequence')
            elif phase == 'prefill':
                record['median_ms'] = median('median_ms')
                record['ktokens_per_second'] = value / record['median_ms']
                record['peak_bytes'] = median('steady_peak_bytes')
            else:
                record['compute_kernels_per_step'] = median('kernels_per_step')
        records.append(record)
    if records:
        target = directory / 'session_medians.csv'
        temporary = target.with_suffix('.tmp')
        with temporary.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(target)
