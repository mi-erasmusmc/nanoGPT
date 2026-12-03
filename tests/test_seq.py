"""
Correctness checks for the sequence additions (model.py packing and KV-cache sampling,
seqdata.py batching). Small random models, no data needed. Needs a CUDA GPU.
$ python tests/test_seq.py      (or pytest tests/test_seq.py)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model import GPT, GPTConfig, document_block_mask  # noqa: E402
import seqdata  # noqa: E402

DEV = 'cuda'


def small_model(block_size=128, vocab=97, bias=False, seed=0):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(block_size=block_size, vocab_size=vocab, n_layer=2, n_head=2, n_embd=64,
                      dropout=0.0, bias=bias)).to(DEV)
    return m.eval()


class FakeSeqs:
    """seqdata.Sequences stand-in backed by in-memory arrays."""
    def __init__(self, seqs):
        self.seqs = seqs
        self.lengths = np.array([len(s) for s in seqs])
    def get(self, i, max_len):
        return np.asarray(self.seqs[i][:max_len], dtype=np.int64)


def per_sequence_loss_sum(m, seqs, block_size):
    tot = 0.0
    for s in seqs:
        s = torch.tensor(s[:block_size + 1], device=DEV)[None]
        _, loss = m(s[:, :-1], s[:, 1:], reduction='sum')
        tot += loss.item()
    return tot


def test_batch_modes_match_one_sequence_at_a_time():
    """pad, bucket and pack give the same summed loss as running each sequence alone."""
    T = 128
    rng = np.random.default_rng(0)
    seqs = [rng.integers(0, 97, size=n) for n in (5, 40, 17, 129, 300, 2, 64, 90, 33)]
    data = FakeSeqs(seqs)
    m = small_model(T)
    ref = per_sequence_loss_sum(m, seqs, T)
    for mode in ('pad', 'bucket', 'pack'):
        plan = seqdata.make_plan(mode, data.lengths, 4, T, rng)
        tot = 0.0
        for b in plan:
            X, Y, P, D = (None if a is None else torch.from_numpy(a).to(DEV)
                          for a in seqdata.collate(data, b, mode, 4, T, round_to=16))
            M = document_block_mask(D) if D is not None else None
            with torch.no_grad():
                _, loss = m(X, Y, pos=P, block_mask=M, reduction='sum')
            tot += loss.item()
        assert abs(tot - ref) < 1e-3 * abs(ref), (mode, tot, ref)
        print(f"  {mode}: summed loss {tot:.4f} = one at a time {ref:.4f}")


def test_pack_plan_uses_every_sequence_once():
    rng = np.random.default_rng(1)
    lengths = rng.integers(1, 3000, size=5000)
    T = 2048
    plan = seqdata.plan_pack(lengths, 8, T, rng, pool=1000)
    rows = [r for b in plan for r in b]
    used = sorted(i for r in rows for i in r)
    assert used == sorted(np.flatnonzero(lengths > 1).tolist())
    need = seqdata.n_targets(lengths, T)
    fill = [need[r].sum() for r in rows]
    assert max(fill) <= T
    print(f"  pack: {len(rows)} rows, {np.mean(fill) / T:.3f} full")


def test_kv_cache_matches_full_forward():
    """Incremental logits from the key/value cache equal a full forward pass."""
    m = small_model(64)
    torch.manual_seed(1)
    seq = torch.randint(0, 97, (3, 64), device=DEV)
    cfg = m.config
    cache = torch.empty(cfg.n_layer, 2, 3, cfg.n_head, 64, cfg.n_embd // cfg.n_head, device=DEV)
    with torch.no_grad():
        full = torch.stack([m(seq[:, :t + 1])[0][:, -1] for t in range(64)], 1)
        inc = [m._forward_cached(seq[:, :4], 0, cache)]
        for t in range(4, 64):
            inc.append(m._forward_cached(seq[:, t:t + 1], t, cache))
    inc = torch.stack(inc, 1)
    err = (full[:, 3:] - inc).abs().max().item()
    assert err < 1e-4, err
    print(f"  KV cache: max |logit diff| {err:.1e}")


def test_generate_fast_lengths_and_eos():
    m = small_model(64)
    idx = torch.full((50, 1), 1, dtype=torch.long, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    lengths = torch.randint(2, 66, (50,))
    out = m.generate_fast(idx, 64, lengths=lengths, generator=g)
    assert [len(o) for o in out] == lengths.clamp(max=65).tolist()
    out = m.generate_fast(idx, 64, eos_id=5, generator=g)
    for o in out:
        assert len(o) == 65 or (o[-1] == 5 and (o[1:-1] != 5).all())
    assert all(len(o) <= 65 for o in out)
    print(f"  generate_fast: forced lengths ok; eos stops ok (mean length {np.mean([len(o) for o in out]):.1f})")


def test_generate_fast_distribution():
    """First sampled token: frequencies match the model's probabilities."""
    m = small_model(16, vocab=11)
    idx = torch.zeros((20000, 1), dtype=torch.long, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    out = torch.stack(m.generate_fast(idx, 1, generator=g))[:, 1]
    with torch.no_grad():
        p = torch.softmax(m(idx[:1])[0][0, -1].double(), -1).cpu()
    freq = torch.bincount(out, minlength=11).double() / len(out)
    z = ((freq - p).abs() / (p * (1 - p) / len(out)).sqrt()).max().item()
    assert z < 5, z
    print(f"  generate_fast: first-token frequencies match (max |z| {z:.1f})")


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            print(name)
            f()
    print("all passed")
