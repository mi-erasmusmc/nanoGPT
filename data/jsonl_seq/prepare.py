"""
Convert your own tokenised sequences to the format train_seq.py reads (see seqdata.py).

Input: one JSON object per line holding a list of integer token ids, e.g.
    {"tokens": [2, 517, 88, 3]}
Each list should start with your BOS id and end with your EOS id.

$ python data/jsonl_seq/prepare.py --train=train.jsonl --val=val.jsonl --out=data/mydata \
      --bos_id=2 --eos_id=3 [--key=tokens] [--vocab_size=16353]
vocab_size defaults to the largest id + 1. Then train with --dataset=mydata.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from seqdata import write_split, save_meta  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--train', required=True, help='training JSONL file')
ap.add_argument('--val', required=True, help='validation JSONL file')
ap.add_argument('--out', required=True, help='output dataset directory')
ap.add_argument('--key', default='tokens', help='JSON field holding token ids')
ap.add_argument('--vocab_size', type=int, default=0, help='0 = max token id + 1')
ap.add_argument('--bos_id', type=int, default=-1)
ap.add_argument('--eos_id', type=int, default=-1)
ap.add_argument('--pad_id', type=int, default=-1)
args = ap.parse_args()

def read(path):
    with open(path) as f:
        return [np.asarray(json.loads(line)[args.key], dtype=np.int64) for line in f if line.strip()]

data = {'train': read(args.train), 'val': read(args.val)}
max_id = max((int(s.max()) for v in data.values() for s in v if len(s)), default=-1)
vocab_size = args.vocab_size or (max_id + 1)
os.makedirs(args.out, exist_ok=True)
for split, seqs in data.items():
    dtype = write_split(args.out, split, seqs, vocab_size)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    mean_l = lens.mean() if len(lens) else 0.0
    max_l = int(lens.max()) if len(lens) else 0
    print(f"{split}: {len(seqs):,} sequences, {lens.sum():,} tokens, mean length {mean_l:.0f}, "
          f"max {max_l:,}")
meta = dict(vocab_size=vocab_size, dtype=np.dtype(dtype).name)
for k in ('bos_id', 'eos_id', 'pad_id'):
    if getattr(args, k) >= 0:
        meta[k] = getattr(args, k)
save_meta(args.out, meta)
print(f"wrote {args.out} (vocab_size {vocab_size})")
