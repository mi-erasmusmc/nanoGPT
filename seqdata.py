"""
Datasets of many separate, variable-length sequences (e.g. one sequence per patient,
document or session), and three ways to batch them for training.

Storage, per split, next to a meta.pkl:
    {split}.bin           all sequences' tokens back to back (uint16, or uint32 if meta
                          says so), each sequence normally starting with BOS and ending with EOS
    {split}_offsets.npy   int64 array of n_sequences + 1 start offsets into {split}.bin
meta.pkl: dict with vocab_size, dtype ('uint16' or 'uint32'), and optionally bos_id, eos_id.

Batching (every mode trains on the same next-token targets; only the layout differs):
    pad     one sequence per row, padded to block_size (the simple baseline: on data with
            short sequences most of the compute is spent on padding)
    bucket  sequences of similar length batched together and padded only to the longest
            in the batch (rounded up to round_to). Standard attention.
    pack    whole sequences packed into rows of block_size; attention is restricted to each
            sequence (FlexAttention document mask) and positions restart at 0 for each
            sequence, so the model sees exactly what it would see with one sequence per row.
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
    """Write a list of 1-D integer arrays as {split}.bin and {split}_offsets.npy."""
    assert vocab_size > 0, f"vocab_size must be positive, got {vocab_size}"
    dtype = np.uint16 if vocab_size <= 2**16 else np.uint32
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    bin_path = os.path.join(data_dir, f'{split}.bin')
    total = int(offsets[-1])
    if total == 0:
        open(bin_path, 'wb').close()
    else:
        arr = np.memmap(bin_path, dtype=dtype, mode='w+', shape=(total,))
        for s, o in zip(seqs, offsets[:-1]):
            if len(s) == 0:
                continue
            a = np.asarray(s)
            if int(a.min()) < 0 or int(a.max()) >= vocab_size:
                raise ValueError(f"token id out of range [0, {vocab_size - 1}]")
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
            if int(self.offsets[-1]) == 0:
                self._tokens = np.empty(0, dtype=self.dtype)
            else:
                self._tokens = np.memmap(self.path, dtype=self.dtype, mode='r')
        return self._tokens

    def __len__(self):
        return len(self.lengths)

    def get(self, i, max_len):
        o = self.offsets[i]
        return np.asarray(self.tokens[o:o + min(self.lengths[i], max_len)], dtype=np.int64)


# ---------------------------------------------------------------------------------------
# batch plans: a batch is a list of rows, a row is a list of sequence indices

def n_targets(lengths, block_size):
    """Next-token targets each sequence contributes (after cutting to block_size + 1)."""
    return np.maximum(0, np.minimum(lengths, block_size + 1) - 1)


def plan_pad(lengths, batch_size, rng, shuffle=True):
    order = rng.permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    order = order[lengths[order] > 1]
    return [[[int(i)] for i in order[j:j + batch_size]] for j in range(0, len(order), batch_size)]


def plan_bucket(lengths, batch_size, rng, pool=64, shuffle=True):
    """Random pools of pool * batch_size sequences, sorted by length within each pool."""
    order = rng.permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    order = order[lengths[order] > 1]
    batches = []
    for j in range(0, len(order), pool * batch_size):
        chunk = order[j:j + pool * batch_size]
        chunk = chunk[np.argsort(lengths[chunk], kind='stable')]
        batches += [[[int(i)] for i in chunk[k:k + batch_size]] for k in range(0, len(chunk), batch_size)]
    if shuffle:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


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


def make_plan(mode, lengths, batch_size, block_size, rng, shuffle=True, bucket_pool=64, pack_pool=4096):
    if mode == 'pad':
        return plan_pad(lengths, batch_size, rng, shuffle)
    if mode == 'bucket':
        return plan_bucket(lengths, batch_size, rng, bucket_pool, shuffle)
    if mode == 'pack':
        return plan_pack(lengths, batch_size, block_size, rng, pack_pool, shuffle)
    raise ValueError(f"unknown batch mode {mode!r} (pad, bucket or pack)")


def collate(seqs, batch, mode, batch_size, block_size, round_to=64):
    """
    Build numpy arrays for one batch. Always batch_size rows (missing rows are empty), so
    the shapes stay constant for torch.compile. Returns X, Y, P, D; P (positions) and
    D (sequence id of every position, for the attention mask) are None unless mode is 'pack'.
    """
    if mode == 'pack':
        T = block_size
    else:
        longest = max(min(seqs.lengths[row[0]], block_size + 1) - 1 for row in batch)
        T = block_size if mode == 'pad' else min(block_size, -(-longest // round_to) * round_to)
    X = np.zeros((batch_size, T), dtype=np.int64)
    Y = np.full((batch_size, T), -1, dtype=np.int64)
    P = D = None
    if mode == 'pack':
        P = np.zeros((batch_size, T), dtype=np.int64)
        D = np.empty((batch_size, T), dtype=np.int64)
    for r in range(batch_size):
        c = 0
        for d, i in enumerate(batch[r] if r < len(batch) else []):
            s = seqs.get(i, block_size + 1)
            n = len(s) - 1
            X[r, c:c + n], Y[r, c:c + n] = s[:-1], s[1:]
            if mode == 'pack':
                P[r, c:c + n] = np.arange(n)
                D[r, c:c + n] = d
            c += n
        if mode == 'pack':
            D[r, c:] = -1 - np.arange(T - c)   # each padding position is its own "sequence"
    return X, Y, P, D
