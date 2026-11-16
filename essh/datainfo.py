from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
DEFAULT_DIRS = {50304: 'data/fineweb_edu_gpt2_5b', 128256: 'data/fineweb_edu_llama31_100b'}
ENV_DIRS = {50304: 'ESSH_DATA_GPT2', 128256: 'ESSH_DATA_LLAMA'}

def resolve(vocab_size: int | None=None, data_dir: str | None=None):
    if data_dir is None:
        if vocab_size is not None and os.environ.get(ENV_DIRS.get(int(vocab_size), '')):
            data_dir = os.environ[ENV_DIRS[int(vocab_size)]]
        elif vocab_size is None or int(vocab_size) not in DEFAULT_DIRS:
            raise ValueError(f'no default data dir for vocab_size={vocab_size}')
        else:
            data_dir = DEFAULT_DIRS[int(vocab_size)]
    d = Path(data_dir)
    m = json.loads((d / 'manifest.json').read_text())
    dtype = np.uint32 if 'uint32' in m.get('dtype', 'uint16') else np.uint16
    vocab = int(m['model_vocab'])
    if vocab_size is not None and int(vocab_size) != vocab:
        raise ValueError(f'checkpoint vocab {vocab_size} != data manifest vocab {vocab} ({d})')
    return dict(data_dir=str(d), dtype=dtype, vocab=vocab, train=str(d / m['train_file']), val=str(d / m['val_file']))

def open_val(vocab_size: int | None=None, data_dir: str | None=None):
    info = resolve(vocab_size, data_dir)
    return (np.memmap(info['val'], dtype=info['dtype'], mode='r'), info)
