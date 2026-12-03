"""
Datasets of many separate, variable-length sequences (e.g. one sequence per patient,
document or session), packed into fixed-size rows for training.

Storage, per split, next to a meta.pkl:
    {split}.bin           all sequences' tokens back to back (uint16, or uint32 if meta
                          says so), each sequence normally starting with BOS and ending with EOS
    {split}_offsets.npy   int64 array of n_sequences + 1 start offsets into {split}.bin
meta.pkl: dict with vocab_size, dtype ('uint16' or 'uint32'), and optionally bos_id, eos_id.

Packing puts whole sequences into rows of block_size; attention is restricted to each
sequence via cumulative lengths (cu_seqlens) and positions restart at 0 for each sequence,
so the model computes exactly what it would see with one sequence per row.
A sequence longer than block_size + 1 tokens is cut to its first block_size + 1 tokens.
Targets are -1 where nothing is predicted (padding).
"""
import os
import pickle

import numpy as np


def load_meta(data_dir):
    with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
        return pickle.load(f)


def save_meta(data_dir, meta):
    with open(os.path.join(data_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)


def write_split(data_dir, split, seqs, vocab_size):
    """Write an iterable of 1-D integer arrays as {split}.bin and {split}_offsets.npy."""
    assert vocab_size > 0, f"vocab_size must be positive, got {vocab_size}"
    dtype = np.uint16 if vocab_size <= 2**16 else np.uint32
    arrays = []
    for s in seqs:
        a = np.asarray(s)
        if a.ndim != 1:
            raise ValueError(f"expected 1-D token sequence, got shape {a.shape}")
        if len(a) and (int(a.min()) < 0 or int(a.max()) >= vocab_size):
            raise ValueError(f"token id out of range [0, {vocab_size - 1}]")
        arrays.append(a)
    lengths = np.array([len(a) for a in arrays], dtype=np.int64)
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    bin_path = os.path.join(data_dir, f'{split}.bin')
    total = int(offsets[-1])
    if total == 0:
        open(bin_path, 'wb').close()
    else:
        arr = np.memmap(bin_path, dtype=dtype, mode='w+', shape=(total,))
        for a, o in zip(arrays, offsets[:-1]):
            if len(a):
                arr[o:o + len(a)] = a
        arr.flush()
    np.save(os.path.join(data_dir, f'{split}_offsets.npy'), offsets)
    return dtype


class Sequences:
    """Read-only view of one split."""

    def __init__(self, data_dir, split):
        meta = load_meta(data_dir)
        self.dtype = np.dtype(meta.get('dtype', 'uint16'))
        self.offsets = np.load(os.path.join(data_dir, f'{split}_offsets.npy'))
        self.lengths = np.diff(self.offsets)
        self.path = os.path.join(data_dir, f'{split}.bin')
        self._tokens = None

    @property
    def tokens(self):
        if self._tokens is None:
            total = int(self.offsets[-1])
            if total == 0:
                self._tokens = np.empty(0, dtype=self.dtype)
            else:
                self._tokens = np.memmap(self.path, dtype=self.dtype, mode='r')
                assert len(self._tokens) == total, (
                    f"{self.path}: expected {total} {self.dtype} tokens, found {len(self._tokens)}"
                )
        return self._tokens

    def __len__(self):
        return len(self.lengths)

    def get(self, i, max_len=None):
        n = len(self.lengths)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        o = int(self.offsets[i])
        L = int(self.lengths[i])
        if max_len is not None:
            L = min(L, max_len)
        return np.asarray(self.tokens[o:o + L], dtype=np.int64)

    def __getitem__(self, i):
        return self.get(i)


# ---------------------------------------------------------------------------------------
# batch plans: a batch is a list of rows, a row is a list of sequence indices

def n_targets(lengths, block_size):
    """Next-token targets each sequence contributes (after cutting to block_size + 1)."""
    return np.maximum(1, np.minimum(lengths, block_size + 1)) - 1


def plan_pack(lengths, batch_size, block_size, rng, pool=4096, shuffle=True):
    """
    First-fit-decreasing packing of whole sequences into rows of block_size targets,
    within random pools of `pool` sequences (pools keep it fast and the rows mixed).
    """
    need = n_targets(lengths, block_size)
    order = rng.permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    order = order[need[order] > 0]
    rows = []
    for j in range(0, len(order), pool):
        chunk = order[j:j + pool]
        chunk = chunk[np.argsort(-need[chunk], kind='stable')]
        free = np.empty(len(chunk), dtype=np.int64)   # at most one row per sequence
        prow = []
        for i in chunk:
            n = need[i]
            fits = np.flatnonzero(free[:len(prow)] >= n)
            if len(fits):
                r = fits[0]
                prow[r].append(int(i))
                free[r] -= n
            else:
                free[len(prow)] = block_size - n
                prow.append([int(i)])
        rows += prow
    if shuffle:
        rows = [rows[i] for i in rng.permutation(len(rows))]
    return [rows[j:j + batch_size] for j in range(0, len(rows), batch_size)]


def collate(seqs, batch, batch_size, block_size):
    """
    Build numpy arrays (X, Y, P, cu_seqlens) for one packed batch of shape (batch_size, block_size).
    Missing rows are left empty so shapes stay constant for torch.compile.
    P holds per-sequence positions (restarting at 0); cu_seqlens (int32) holds cumulative
    segment lengths across the flattened batch [0, ..., batch_size * block_size].
    """
    X = np.zeros((batch_size, block_size), dtype=np.int64)
    Y = np.full((batch_size, block_size), -1, dtype=np.int64)
    P = np.zeros((batch_size, block_size), dtype=np.int64)
    cu = [0]
    offset = 0
    for r in range(batch_size):
        c = 0
        for i in (batch[r] if r < len(batch) else ()):
            s = seqs.get(i, block_size + 1)
            n = len(s) - 1
            X[r, c:c + n], Y[r, c:c + n] = s[:-1], s[1:]
            P[r, c:c + n] = np.arange(n)
            c += n
            offset += n
            cu.append(offset)
        if c < block_size:  # isolate trailing padding / empty row in its own segment
            offset += block_size - c
            cu.append(offset)
    return X, Y, P, np.asarray(cu, dtype=np.int32)
