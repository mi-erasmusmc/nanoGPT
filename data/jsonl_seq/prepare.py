"""
Convert your own tokenised sequences to the format train_seq.py reads (see seqdata.py).

Input: one JSON object per line holding a list of integer token ids, e.g.
    {"tokens": [2, 517, 88, 3]}
Each list should start with your BOS id and end with your EOS id.

$ python data/jsonl_seq/prepare.py --train=train.jsonl --val=val.jsonl --out=data/mydata \
      --bos_id=2 --eos_id=3 [--key=tokens] [--vocab_size=16353]
vocab_size defaults to the largest id + 1. Then train with --dataset=mydata.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from seqdata import write_split, save_meta  # noqa: E402

args = dict(key='tokens', vocab_size='0', bos_id='-1', eos_id='-1', pad_id='-1')
valid = set(args) | {'train', 'val', 'out'}
for arg in sys.argv[1:]:
    if arg in ('-h', '--help'):
        raise SystemExit(__doc__)
    if '=' not in arg:
        raise SystemExit(f"expected --key=value, got {arg}\n{__doc__}")
    k, v = arg.lstrip('-').split('=', 1)
    if k not in valid:
        raise SystemExit(f"unknown argument --{k}\n{__doc__}")
    args[k] = v
for k in ('train', 'val', 'out'):
    if k not in args:
        raise SystemExit(__doc__)

def read(path):
    with open(path) as f:
        return [np.asarray(json.loads(line)[args['key']], dtype=np.int64) for line in f if line.strip()]

data = {split: read(args[split]) for split in ('train', 'val')}
max_id = max((int(s.max()) for v in data.values() for s in v if len(s)), default=-1)
vocab_size = int(args['vocab_size']) or (max_id + 1)
os.makedirs(args['out'], exist_ok=True)
for split, seqs in data.items():
    dtype = write_split(args['out'], split, seqs, vocab_size)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    mean_l = lens.mean() if len(lens) else 0.0
    max_l = int(lens.max()) if len(lens) else 0
    print(f"{split}: {len(seqs):,} sequences, {lens.sum():,} tokens, mean length {mean_l:.0f}, "
          f"max {max_l:,}")
meta = dict(vocab_size=vocab_size, dtype=np.dtype(dtype).name)
for k in ('bos_id', 'eos_id', 'pad_id'):
    if int(args[k]) >= 0:
        meta[k] = int(args[k])
save_meta(args['out'], meta)
print(f"wrote {args['out']} (vocab_size {vocab_size})")
