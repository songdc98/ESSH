import json
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
specs = {'gpt2': dict(vocab=50304, real=50257, dtype=np.uint16, tag='uint16-little-endian', train=24000000), 'llama31': dict(vocab=128256, real=128000, dtype=np.uint32, tag='uint32-little-endian', train=8000000)}
for name, s in specs.items():
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261111)
    for fname, n in (('train.bin', s['train']), ('val.bin', 8000000)):
        path = d / fname
        if path.exists() and path.stat().st_size == n * np.dtype(s['dtype']).itemsize:
            continue
        rng.integers(0, s['real'], n, dtype=np.int64).astype(s['dtype']).tofile(path)
    (d / 'manifest.json').write_text(json.dumps(dict(dtype=s['tag'], model_vocab=s['vocab'], train_file='train.bin', val_file='val.bin', note='random token ids (seed 20261111) for training-throughput probes only; not a corpus', format_version=1), indent=1))
    print(name, 'ok', d)
