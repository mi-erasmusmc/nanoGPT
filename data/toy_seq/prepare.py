"""
A synthetic dataset of many variable-length sequences, for trying train_seq.py and
sample_seq.py without real data.

Each sequence is BOS, then tokens, then EOS. Lengths are log-normal (median ~550,
long right tail, capped at max_len), so most sequences are much shorter than the
longest ones: the case where padding wastes most of the compute. Each sequence draws
its own small set of "active" tokens (Zipf-distributed over the vocabulary) and its
tokens repeat from that set, so a good model has to use the sequence's own history.

$ python data/toy_seq/prepare.py                     # 50,000 train / 5,000 val
$ python data/toy_seq/prepare.py --n_train=200000    # bigger
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from seqdata import write_split, save_meta  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--n_train', type=int, default=50_000)
ap.add_argument('--n_val', type=int, default=5_000)
ap.add_argument('--vocab_size', type=int, default=4096)
ap.add_argument('--max_len', type=int, default=8000)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
n_train, n_val, vocab_size, max_len, seed = args.n_train, args.n_val, args.vocab_size, args.max_len, args.seed
assert n_train >= 0 and n_val >= 0 and vocab_size > 3 and max_len >= 3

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
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    mean_l = lens.mean() if len(lens) else 0.0
    med_l = float(np.median(lens)) if len(lens) else 0.0
    max_l = int(lens.max()) if len(lens) else 0
    print(f"{split}: {n:,} sequences, {lens.sum():,} tokens, mean length {mean_l:.0f}, "
          f"median {med_l:.0f}, max {max_l:,}")
save_meta(here, dict(vocab_size=vocab_size, dtype=np.dtype(dtype).name,
                     pad_id=PAD, bos_id=BOS, eos_id=EOS))
