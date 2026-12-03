"""
Sample many whole sequences from a train_seq.py checkpoint with the batched KV-cache
sampler (GPT.generate_fast). Each sequence starts from BOS and stops at EOS or after
block_size + 1 tokens. Output uses the dataset format (seqdata.py), so the samples can
be read with seqdata.Sequences(out_dir, 'samples') and compared with the real data.

$ python sample_seq.py --out_dir=out-toy-seq --num_samples=10000
For the fastest sampling, export to Hugging Face (export_hf.py) and use sample_vllm.py.
"""
import os
import time

import numpy as np
import torch

from model import GPTConfig, GPT
from seqdata import write_split, save_meta

# -----------------------------------------------------------------------------
out_dir = 'out-seq' # folder with ckpt.pt; samples are written here
num_samples = 1000
batch_size = 0 # sequences sampled together; 0 = as many as the KV cache fits in 80% of free memory
max_new_tokens = 0 # 0 = up to block_size + 1 tokens in all
temperature = 1.0
top_k = 0 # 0 = off
seed = 1337
device = 'cuda'
dtype = 'float32' # 'float32' (exact), 'bfloat16' or 'float16' (faster)
split_name = 'samples'
exec(open('configurator.py').read())
# -----------------------------------------------------------------------------

assert num_samples > 0 and batch_size >= 0 and max_new_tokens >= 0 and top_k >= 0 and temperature > 0
torch.manual_seed(seed)
ck = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
meta = ck.get('meta') or {}
bos, eos = meta.get('bos_id'), meta.get('eos_id')
assert bos is not None, "the dataset's meta.pkl needs bos_id"
model = GPT(GPTConfig(**dict(ck['model_args'], dropout=0.0)))
sd = {k.removeprefix('module.').removeprefix('_orig_mod.'): v for k, v in ck['model'].items()
      if not k.endswith('.attn.bias')}
model.load_state_dict(sd)
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
model.to(device=device, dtype=ptdtype).eval()
max_new = max_new_tokens or model.config.block_size
gen = torch.Generator(device=device).manual_seed(seed)
if not batch_size:
    if 'cuda' in device:
        c = model.config
        elem = torch.finfo(ptdtype).bits // 8
        kv_per_seq = c.n_layer * 2 * min(max_new, c.block_size) * c.n_embd * elem
        topk_ws = 16 * min(top_k, c.vocab_size) if top_k else 0
        per_seq = kv_per_seq + 24 * c.vocab_size + topk_ws  # KV cache + float64 logits/softmax/topk workspace
        batch_size = max(1, min(num_samples, 4096, int(0.8 * torch.cuda.mem_get_info(device)[0] / per_seq)))
        print(f"batch_size {batch_size} ({kv_per_seq / 2**20:.1f} MiB of KV cache per sequence)")
    else:
        batch_size = max(1, min(num_samples, 32))

seqs, t0 = [], time.time()
for i in range(0, num_samples, batch_size):
    b = min(batch_size, num_samples - i)
    idx = torch.full((b, 1), bos, dtype=torch.long, device=device)
    seqs += [s.numpy() for s in model.generate_fast(idx, max_new, temperature=temperature,
                                                    top_k=top_k or None, eos_id=eos, generator=gen)]
    el = time.time() - t0
    print(f"{len(seqs):,}/{num_samples:,} sequences, {1000 * el / len(seqs):.1f} ms/sequence")

lens = np.array([len(s) for s in seqs])
ended = np.mean([s[-1] == eos for s in seqs]) if (eos is not None and len(seqs)) else float('nan')
dtype_out = write_split(out_dir, split_name, seqs, model.config.vocab_size)
save_meta(out_dir, {**meta, 'vocab_size': model.config.vocab_size, 'dtype': np.dtype(dtype_out).name})
mean_len = lens.mean() if len(lens) else 0.0
print(f"wrote {out_dir}/{split_name}.bin: {len(seqs):,} sequences, mean length {mean_len:.0f}, "
      f"{ended:.1%} ended with EOS, {time.time() - t0:.0f}s")
