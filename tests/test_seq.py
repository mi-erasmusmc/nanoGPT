"""
Correctness checks for the sequence additions (model.py packing and KV-cache sampling,
seqdata.py batching). Small random models, no data needed. Needs a CUDA GPU.
$ python tests/test_seq.py      (or pytest tests/test_seq.py)
"""
import os
import subprocess
import sys
import tempfile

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
    for T, bias in ((128, False), (100, True)):
        rng = np.random.default_rng(0)
        seqs = [rng.integers(0, 97, size=n) for n in (5, 40, 17, T + 1, 300, 2, 64, 90, 33)]
        data = FakeSeqs(seqs)
        m = small_model(T, bias=bias)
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
            assert abs(tot - ref) < 1e-3 * abs(ref), (T, bias, mode, tot, ref)
            print(f"  T={T} bias={bias} {mode}: summed loss {tot:.4f} = one at a time {ref:.4f}")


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
    for bias in (False, True):
        m = small_model(64, bias=bias)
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
        assert err < 1e-4, (bias, err)
        print(f"  KV cache (bias={bias}): max |logit diff| {err:.1e}")


def test_write_split_and_sequences_roundtrip():
    """write_split + save_meta + Sequences round-trip for uint16, uint32, empty splits, and bounds."""
    assert seqdata.n_targets(np.array([0, 1, 2, 10]), 5).tolist() == [0, 0, 1, 5]
    with tempfile.TemporaryDirectory() as d:
        for name, vocab, seqs in (
            ('u16', 100, [np.array([1, 5, 2]), np.array([1, 99, 0, 2])]),
            ('u32', 70_000, [np.array([1, 69_999, 2]), np.array([1, 65_536, 2])]),
            ('empty', 100, []),
        ):
            sub = os.path.join(d, name)
            os.makedirs(sub)
            dt = seqdata.write_split(sub, 'train', seqs, vocab)
            seqdata.save_meta(sub, dict(vocab_size=vocab, dtype=np.dtype(dt).name))
            loaded = seqdata.Sequences(sub, 'train')
            assert len(loaded) == len(seqs)
            for i, s in enumerate(seqs):
                assert np.array_equal(loaded.get(i, 1000), s)
        # out-of-range token ids must raise
        for bad in ([np.array([-1, 2])], [np.array([1, 100])]):
            try:
                seqdata.write_split(d, 'bad', bad, 100)
                raise AssertionError("expected ValueError for out-of-range token")
            except ValueError:
                pass
    print("  write_split + Sequences round-trip ok")


def test_generate_fast_lengths_and_eos():
    m = small_model(64)
    idx = torch.full((50, 1), 1, dtype=torch.long, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    lengths = torch.randint(2, 66, (50,))
    out = m.generate_fast(idx, 64, lengths=lengths, generator=g)
    assert [len(o) for o in out] == lengths.clamp(max=65).tolist()
    # multi-token prompt + top_k + forced early compaction
    prompt = torch.randint(0, 97, (20, 4), device=DEV)
    lens2 = torch.tensor([5] * 10 + [20] * 10)
    out2 = m.generate_fast(prompt, 32, top_k=10, lengths=lens2, generator=g)
    assert [len(o) for o in out2] == lens2.tolist()
    assert all(torch.equal(o[:4], prompt[i].cpu()) for i, o in enumerate(out2))
    out = m.generate_fast(idx, 64, eos_id=5, generator=g)
    for o in out:
        assert len(o) == 65 or (o[-1] == 5 and (o[1:-1] != 5).all())
    assert all(len(o) <= 65 for o in out)
    print(f"  generate_fast: forced lengths ok; eos stops ok (mean length {np.mean([len(o) for o in out]):.1f})")


def test_train_resume_and_sample_roundtrip():
    """End-to-end mid-epoch resume (without passing --block_size) and sample_seq -> Sequences."""
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    with tempfile.TemporaryDirectory() as tmp:
        for fn in ('train_seq.py', 'sample_seq.py', 'model.py', 'seqdata.py', 'configurator.py'):
            os.symlink(os.path.join(repo, fn), os.path.join(tmp, fn))
        data_dir = os.path.join(tmp, 'data', 'tiny')
        os.makedirs(data_dir)
        rng = np.random.default_rng(0)
        for split, n in (('train', 60), ('val', 16)):
            seqs = [np.concatenate([[1], rng.integers(3, 40, size=int(rng.integers(4, 50))), [2]]) for _ in range(n)]
            dt = seqdata.write_split(data_dir, split, seqs, 48)
        seqdata.save_meta(data_dir, dict(vocab_size=48, dtype=np.dtype(dt).name, pad_id=0, bos_id=1, eos_id=2))
        out_dir = os.path.join(tmp, 'out')
        common = ['--dataset=tiny', f'--out_dir={out_dir}', '--batch_size=4', '--gradient_accumulation_steps=2',
                  '--n_layer=2', '--n_head=2', '--n_embd=64', '--compile=False', '--eval_interval=2',
                  '--always_save_checkpoint=True']
        # Train 1 epoch with block_size=64 and eval_interval=2 (mid-epoch checkpoint if n_steps is odd)
        subprocess.run([sys.executable, 'train_seq.py', *common, '--block_size=64', '--max_epochs=1'],
                       cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ck_path = os.path.join(out_dir, 'ckpt.pt')
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        assert ck['resume_epoch'] == 0 and ck['resume_step'] == ck['iter_num'] > 0
        # Resume mid-epoch WITHOUT passing --block_size and finish epoch 0
        subprocess.run([sys.executable, 'train_seq.py', *common, '--init_from=resume',
                        '--eval_interval=0', '--max_epochs=1'],
                       cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ck2 = torch.load(ck_path, map_location='cpu', weights_only=False)
        assert ck2['model_args']['block_size'] == 64
        assert ck2['resume_epoch'] == 1 and ck2['resume_step'] == 0
        assert ck2['iter_num'] > ck['iter_num']
        # Sample and read back with seqdata.Sequences
        subprocess.run([sys.executable, 'sample_seq.py', f'--out_dir={out_dir}', '--num_samples=8', '--batch_size=4'],
                       cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        samples = seqdata.Sequences(out_dir, 'samples')
        assert len(samples) == 8 and all(samples.get(i, 100)[0] == 1 for i in range(8))
    print("  train_seq resume + sample_seq -> Sequences round-trip ok")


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
