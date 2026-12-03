"""
Sample many whole sequences with vLLM from a folder made by export_hf.py. Typically 50-100x
faster than one-at-a-time sampling, and several times faster than sample_seq.py.
Output uses the dataset format (seqdata.py): {out}/samples.bin and samples_offsets.npy.

Every sequence starts from BOS and stops at EOS (kept) or after block_size + 1 tokens.
Precision: float32 matches the float32 model to ~1e-4 in log-probability (with
TRITON_F32_DEFAULT=ieee, set below; vLLM's default TF32 attention was ~5e-2 off);
float16 is about twice as fast with ~1e-2 error at the 99th percentile; bfloat16 is
less accurate still. --check N measures it on your model.

$ python sample_vllm.py --model=out-toy-seq/hf --n=100000 --out=out-toy-seq
$ python sample_vllm.py --model=out-toy-seq/hf --check=16 --n=0       # accuracy only
$ python sample_vllm.py --model=out-toy-seq/hf --bench=data/toy_seq   # speed only
--bench forces each sequence's length to one drawn from that dataset's validation split
(EOS ignored), so speed can be measured on an untrained model and compared with bench_seq.py.

vLLM is a separate install (pip install vllm); it pins its own PyTorch version, so a separate
virtual environment is easiest.
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, help='folder from export_hf.py')
ap.add_argument('--out', default='', help='folder for samples.bin / samples_offsets.npy')
ap.add_argument('--n', type=int, default=1000, help='sequences to sample')
ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--top_p', type=float, default=1.0)
ap.add_argument('--top_k', type=int, default=0, help='0 = off')
ap.add_argument('--max_new_tokens', type=int, default=0, help='0 = block_size')
ap.add_argument('--seed', type=int, default=1337)
ap.add_argument('--dtype', default='float32', choices=['float32', 'float16', 'bfloat16'])
ap.add_argument('--gpu_mem', type=float, default=0.5, help="share of the GPU's memory vLLM may use")
ap.add_argument('--max_num_seqs', type=int, default=512)
ap.add_argument('--chunk', type=int, default=20000, help='sequences per generate() call')
ap.add_argument('--check', type=int, default=0, help='compare log-probs with transformers on this many samples')
ap.add_argument('--bench', default='', help='data dir: time forced-length generation, write nothing')
ap.add_argument('--bench_n', type=int, default=2000)
ap.add_argument('--split_name', default='samples', help='output split name (samples.bin / samples_offsets.npy)')
args = ap.parse_args()
if not args.bench and args.n > 0 and not args.out:
    raise SystemExit('--out is required')

# exact float32 attention (see above); the FlashInfer sampler needs nvcc to JIT-compile
if args.dtype == 'float32':
    os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
# no network use: vLLM sends anonymous usage statistics by default; the model is local
for k in ('VLLM_NO_USAGE_STATS', 'DO_NOT_TRACK', 'HF_HUB_OFFLINE'):
    os.environ.setdefault(k, '1')

import numpy as np  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

with open(os.path.join(args.model, 'nanogpt_meta.json')) as f:
    meta = json.load(f)
bos, eos, T = meta['bos_id'], meta['eos_id'], meta['block_size']
assert bos is not None, "nanogpt_meta.json has no bos_id (add bos_id to the dataset's meta.pkl)"
max_new = args.max_new_tokens or T
assert 1 + max_new <= T + 1, f"at most {T} new tokens after BOS"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

t = time.time()
llm = LLM(model=args.model, skip_tokenizer_init=True, dtype=args.dtype, max_model_len=1 + max_new,
          gpu_memory_utilization=args.gpu_mem, max_num_seqs=args.max_num_seqs, seed=args.seed,
          enable_prefix_caching=False, generation_config='vllm')
log(f"vLLM ready in {time.time() - t:.0f}s ({args.dtype})")
prompt = {'prompt_token_ids': [bos]}

if args.bench:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seqdata import Sequences
    lengths = Sequences(args.bench, 'val').lengths
    rng = np.random.default_rng(args.seed)
    lens = np.clip(rng.choice(lengths, args.bench_n), 2, 1 + max_new)
    def go(ls):
        sps = [SamplingParams(temperature=args.temperature, max_tokens=int(L) - 1, ignore_eos=True,
                              detokenize=False) for L in ls]
        t = time.time()
        outs = llm.generate([prompt] * len(ls), sps, use_tqdm=False)
        assert [len(o.outputs[0].token_ids) for o in outs] == [int(L) - 1 for L in ls]
        return time.time() - t
    go(lens[:64])  # warm-up
    el = go(lens)
    log(f"bench ({args.dtype}): {len(lens):,} sequences, mean length {lens.mean():.0f}, "
        f"{1000 * el / len(lens):.2f} ms/sequence, {(lens - 1).sum() / el:,.0f} new tokens/s")
    sys.exit(0)

def sampling(**kw):
    p = dict(temperature=args.temperature, top_p=args.top_p, max_tokens=max_new, detokenize=False)
    if eos is not None:
        p['stop_token_ids'] = [eos]
    if args.top_k:
        p['top_k'] = args.top_k
    return SamplingParams(**{**p, **kw})

if args.check:
    import torch
    from transformers import GPT2LMHeadModel
    gen = llm.generate([prompt] * args.check, sampling(), use_tqdm=False)
    seqs = [([bos] + list(o.outputs[0].token_ids))[:max_new] for o in gen]
    res = llm.generate([{'prompt_token_ids': s} for s in seqs],
                       SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)
    ref = GPT2LMHeadModel.from_pretrained(args.model, dtype=torch.float32).eval()
    diffs = []
    with torch.no_grad():
        for s, r in zip(seqs, res):
            lp = torch.log_softmax(ref(torch.tensor([s])).logits[0].float(), -1)
            diffs += [abs(r.prompt_logprobs[t][s[t]].logprob - lp[t - 1, s[t]].item()) for t in range(1, len(s))]
    diffs.sort()
    if diffs:
        log(f"check ({args.dtype}, {len(seqs)} sequences, {len(diffs):,} tokens): |log-prob difference| "
            f"max {diffs[-1]:.1e}, p99 {diffs[int(0.99 * (len(diffs) - 1))]:.1e}")
    else:
        log(f"check ({args.dtype}, {len(seqs)} sequences): no non-prompt tokens to compare")

if args.n > 0:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seqdata import write_split, save_meta
    seqs, t0 = [], time.time()
    for c in range(0, args.n, args.chunk):
        m = min(args.chunk, args.n - c)
        for o in llm.generate([prompt] * m, sampling(), use_tqdm=False):
            s = [bos] + list(o.outputs[0].token_ids)
            if o.outputs[0].finish_reason == 'stop' and eos is not None and s[-1] != eos:
                s.append(eos)
            seqs.append(np.array(s))
        el = time.time() - t0
        log(f"{len(seqs):,}/{args.n:,} sequences, {1000 * el / len(seqs):.2f} ms/sequence")
    os.makedirs(args.out, exist_ok=True)
    dtype_out = write_split(args.out, args.split_name, seqs, meta['vocab_size'])
    out_meta = dict(vocab_size=meta['vocab_size'], dtype=np.dtype(dtype_out).name)
    for k in ('bos_id', 'eos_id', 'pad_id'):
        if meta.get(k) is not None:
            out_meta[k] = meta[k]
    save_meta(args.out, out_meta)
    lens = np.array([len(s) for s in seqs])
    ended = np.mean([s[-1] == eos for s in seqs]) if eos is not None else float('nan')
    log(f"wrote {args.out}/{args.split_name}.bin: {len(seqs):,} sequences, mean length {lens.mean():.0f}, "
        f"{ended:.1%} ended with EOS")
