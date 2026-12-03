"""
A synthetic dataset of many variable-length sequences, for trying train_seq.py,
sample_seq.py and bench_seq.py without real data.

Each sequence is BOS, then tokens, then EOS. Lengths are log-normal (median ~550,
long right tail, capped at max_len), so most sequences are much shorter than the
longest ones: the case where padding wastes most of the compute. Each sequence draws
its own small set of "active" tokens (Zipf-distributed over the vocabulary) and its
tokens repeat from that set, so a good model has to use the sequence's own history.

$ python data/toy_seq/prepare.py                     # 50,000 train / 5,000 val
$ python data/toy_seq/prepare.py --n_train=200000    # bigger
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from seqdata import write_split, save_meta  # noqa: E402

n_train, n_val = 50_000, 5_000
vocab_size = 4096
max_len = 8000
seed = 0
valid = {'n_train', 'n_val', 'vocab_size', 'max_len', 'seed'}
for arg in sys.argv[1:]:
    if arg in ('-h', '--help'):
        raise SystemExit(__doc__)
    if '=' not in arg:
        raise SystemExit(f"expected --key=value, got {arg}\n{__doc__}")
    k, v = arg.lstrip('-').split('=', 1)
    if k not in valid:
        raise SystemExit(f"unknown argument --{k}\n{__doc__}")
    globals()[k] = int(v)

PAD, BOS, EOS = 0, 1, 2
FIRST = 3  # first ordinary token
rng = np.random.default_rng(seed)
zipf = 1.0 / np.arange(1, vocab_size - FIRST + 1) ** 1.1
zipf /= zipf.sum()

def sequence():
    L = int(np.clip(rng.lognormal(6.3, 0.9), 3, max_len))
    k = 1 + rng.poisson(2 + (L - 2) / 25)           # distinct tokens in this sequence
    active = np.unique(rng.choice(len(zipf), size=k, p=zipf))
    w = rng.dirichlet(np.full(len(active), 0.5))     # uneven use within the sequence
    body = FIRST + active[rng.choice(len(active), size=L - 2, p=w)]
    return np.concatenate([[BOS], body, [EOS]]).astype(np.int64)

here = os.path.dirname(os.path.abspath(__file__))
for split, n in (('train', n_train), ('val', n_val)):
    seqs = [sequence() for _ in range(n)]
    dtype = write_split(here, split, seqs, vocab_size)
    lens = np.array([len(s) for s in seqs])
    print(f"{split}: {n:,} sequences, {lens.sum():,} tokens, mean length {lens.mean():.0f}, "
          f"median {np.median(lens):.0f}, max {lens.max():,}")
save_meta(here, dict(vocab_size=vocab_size, dtype=np.dtype(dtype).name,
                     pad_id=PAD, bos_id=BOS, eos_id=EOS))
