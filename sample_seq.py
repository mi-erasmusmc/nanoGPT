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
from seqdata import write_split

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

torch.manual_seed(seed)
ck = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
meta = ck.get('meta', {})
bos, eos = meta.get('bos_id'), meta.get('eos_id')
assert bos is not None, "the dataset's meta.pkl needs bos_id"
model = GPT(GPTConfig(**dict(ck['model_args'], dropout=0.0)))
model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in ck['model'].items()})
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
model.to(device=device, dtype=ptdtype).eval()
max_new = max_new_tokens or model.config.block_size
gen = torch.Generator(device=device).manual_seed(seed)
if not batch_size:
    c = model.config
    per_seq = c.n_layer * 2 * c.block_size * c.n_embd * torch.finfo(ptdtype).bits // 8
    batch_size = max(1, min(4096, int(0.8 * torch.cuda.mem_get_info()[0] / per_seq)))
    print(f"batch_size {batch_size} ({per_seq / 2**20:.0f} MiB of KV cache per sequence)")

seqs, t0 = [], time.time()
for i in range(0, num_samples, batch_size):
    b = min(batch_size, num_samples - i)
    idx = torch.full((b, 1), bos, dtype=torch.long, device=device)
    seqs += [s.numpy() for s in model.generate_fast(idx, max_new, temperature=temperature,
                                                    top_k=top_k or None, eos_id=eos, generator=gen)]
    el = time.time() - t0
    print(f"{len(seqs):,}/{num_samples:,} sequences, {1000 * el / len(seqs):.1f} ms/sequence")

lens = np.array([len(s) for s in seqs])
ended = np.mean([eos is not None and s[-1] == eos for s in seqs])
write_split(out_dir, split_name, seqs, model.config.vocab_size)
print(f"wrote {out_dir}/{split_name}.bin: {len(seqs):,} sequences, mean length {lens.mean():.0f}, "
      f"{ended:.1%} ended with EOS, {time.time() - t0:.0f}s")
