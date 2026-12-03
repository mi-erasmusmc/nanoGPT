"""
Training and sampling speed on a sequence dataset (seqdata.py format), with random weights.
Speed depends on the model shape and the sequence lengths, not on the weights, so this
needs no trained model; it uses the dataset's real lengths.

Training variants (one optimizer step = about --target_seqs sequences, as in training):
    pad, bucket, pack, each optionally +compile (e.g. 'pack+compile')
  Each variant runs at the largest micro-batch whose worst case (every row full) fits in
  --mem_frac of GPU memory: a layout that needs less memory gets a bigger batch, as it
  would in real use.
Sampling variants (lengths forced to lengths drawn from the validation split):
    generate  model.generate(): one sequence at a time, whole sequence re-run per token
    fast32    model.generate_fast(): batched, KV cache, float32
    fast16    the same in bfloat16
  For vLLM, see sample_vllm.py --bench.

$ python bench_seq.py --dataset=toy_seq
$ python bench_seq.py --dataset=toy_seq --train=pack+compile --infer= --n_layer=8 --n_embd=512 --n_head=8
"""
import gc
import os
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model import GPTConfig, GPT, document_block_mask  # noqa: E402
from seqdata import Sequences, load_meta, make_plan, collate, n_targets  # noqa: E402

# -----------------------------------------------------------------------------
dataset = 'toy_seq'
train = 'pad,bucket,pack,pack+compile'
infer = 'generate,fast32,fast16'
block_size = 2048
n_layer = 6
n_head = 6
n_embd = 384
bias = False
target_seqs = 64 # sequences per optimizer step
steps = 30 # timed micro-batches
warmup = 5
bucket_round = 64
mem_frac = 0.8
max_micro = 64
gen_n = 4 # sequences for 'generate' (slow)
fast_n = 1024 # sequences for fast32 / fast16
fast_batch = 0 # 0 = as many as the KV cache fits in 80% of free memory
dtype = 'bfloat16'
exec(open('configurator.py').read())
# -----------------------------------------------------------------------------

device = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(mem_frac)
data_dir = os.path.join('data', dataset)
meta = load_meta(data_dir)
data = Sequences(data_dir, 'train')
val = Sequences(data_dir, 'val')
mean_n = n_targets(data.lengths, block_size).mean()
ctx = torch.amp.autocast(device_type='cuda', dtype={'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[dtype], enabled=(dtype != 'float32'))
print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}; {dataset}: mean {mean_n:.0f} targets per "
      f"sequence, {mean_n / block_size:.1%} of a padded row")

def free():
    gc.collect()
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

def new_model(dt=torch.float32):
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=block_size, vocab_size=meta['vocab_size'], n_layer=n_layer, n_head=n_head,
                    n_embd=n_embd, bias=bias, dropout=0.0)
    return GPT(cfg).to(device=device, dtype=dt)

def to_dev(a):
    return None if a is None else torch.from_numpy(a).pin_memory().to(device, non_blocking=True)

def step_fn(model, mode):
    def step(X, Y, P, D):
        M = document_block_mask(D) if D is not None else None
        with ctx:
            return model(X, Y, pos=P, block_mask=M, reduction='sum')[1]
    return step

def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e) or 'ALLOC_FAILED' in str(e)

def fits(step, opt, mode, B):
    """One worst-case step at micro-batch B (every row full) under the memory cap?"""
    free()
    X = torch.randint(0, meta['vocab_size'], (B, block_size), device=device)
    P = torch.arange(block_size, device=device).expand(B, -1).contiguous() if mode == 'pack' else None
    D = torch.zeros(B, block_size, dtype=torch.long, device=device) if mode == 'pack' else None
    try:
        step(X, X, P, D).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved() <= 0.92 * mem_frac * torch.cuda.get_device_properties(0).total_memory
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        opt.zero_grad(set_to_none=True)
        return False

def bench_train(variant):
    flags = set(variant.split('+'))
    mode = next(m for m in ('pad', 'bucket', 'pack') if m in flags)
    model = new_model()
    opt = model.configure_optimizers(0.1, 3e-4, (0.9, 0.95), 'cuda')
    net = torch.compile(model, dynamic=False) if 'compile' in flags else model
    if 'compile' in flags:
        torch._dynamo.config.cache_size_limit = 64
    step = step_fn(net, mode)
    B = next((b for b in (64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if b <= max_micro and fits(step, opt, mode, b)), 0)
    assert B, "micro-batch 1 does not fit"
    rng = np.random.default_rng(0)
    plan = make_plan(mode, data.lengths, B, block_size, rng)
    assert plan, "dataset has no valid sequences"
    need = steps + warmup
    if len(plan) < need:
        plan = (plan * -(-need // len(plan)))[:need]
    else:
        plan = plan[:need]
    batches = [collate(data, b, mode, B, block_size, bucket_round) for b in plan]
    seqs_per_batch = np.mean([sum(len(r) for r in b) for b in plan])
    accum = max(1, round(target_seqs / seqs_per_batch))
    shapes = set()
    for X, Y, P, D in batches:  # compile every shape before timing
        if X.shape not in shapes:
            shapes.add(X.shape)
            step(*map(to_dev, (X, Y, P, D))).backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tokens = 0
    for i, (X, Y, P, D) in enumerate(batches):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        n = int((Y >= 0).sum())
        (step(*map(to_dev, (X, Y, P, D))) / (n * accum)).backward()
        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if i >= warmup:
            tokens += n
    torch.cuda.synchronize()
    tps = tokens / (time.perf_counter() - t0)
    real = tokens / sum(X.size for X, *_ in batches[warmup:])
    print(f"train {variant:14s} micro-batch {B:3d} x accum {accum:2d}: {tps:10,.0f} target tokens/s, "
          f"{real:.0%} of slots real, epoch of {len(data):,} sequences {len(data) * mean_n / tps / 60:.1f} min",
          flush=True)
    del model, net, opt, step
    free()
    return tps

def bench_infer(variant, lens):
    model = new_model(torch.bfloat16 if variant == 'fast16' else torch.float32).eval()
    if variant == 'generate':
        model.generate(torch.full((1, 1), 1, device=device), 2)  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for L in lens:
            model.generate(torch.full((1, 1), 1, device=device), int(L) - 1)
    else:
        g = torch.Generator(device=device).manual_seed(0)
        model.generate_fast(torch.full((1, 1), 1, dtype=torch.long, device=device), 2, generator=g)  # warm-up
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        total_mem = torch.cuda.get_device_properties(0).total_memory
        cap_mem = mem_frac * total_mem - torch.cuda.memory_reserved()
        avail = max(0, min(torch.cuda.mem_get_info()[0], cap_mem))
        per_seq = n_layer * 2 * block_size * n_embd * (2 if variant == 'fast16' else 4) + 24 * meta['vocab_size']
        fb = fast_batch or max(1, int(0.75 * avail / per_seq))
        t0 = time.perf_counter()
        for i in range(0, len(lens), fb):
            ls = torch.as_tensor(lens[i:i + fb])
            idx = torch.full((len(ls), 1), 1, dtype=torch.long, device=device)
            model.generate_fast(idx, block_size, lengths=ls, generator=g)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    print(f"infer {variant:9s} {len(lens):5d} sequences (mean length {lens.mean():.0f}): "
          f"{1000 * el / len(lens):8.2f} ms/sequence, {(lens - 1).sum() / el:10,.0f} new tokens/s", flush=True)
    del model
    free()

for v in [v.strip() for v in train.split(',') if v.strip()]:
    bench_train(v)
rng = np.random.default_rng(1)
clipped = np.clip(val.lengths, 2, block_size + 1)
fast_lens = rng.choice(clipped, fast_n)
gen_lens = np.quantile(clipped, (np.arange(gen_n) + 0.5) / gen_n).astype(np.int64) if gen_n > 0 else np.empty(0, dtype=np.int64)
for v in [v.strip() for v in infer.split(',') if v.strip()]:
    bench_infer(v, gen_lens if v == 'generate' else fast_lens)
