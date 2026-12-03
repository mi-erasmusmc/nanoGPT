"""
Sample many whole sequences with vLLM from a folder made by export_hf.py. Typically 50-100x
faster than one-at-a-time sampling, and faster than sample_seq.py at large scale.
Output uses the dataset format (seqdata.py): {out_dir}/{split_name}.bin, offsets, and meta.pkl.

Every sequence starts from BOS and stops at EOS (kept) or after block_size + 1 tokens.
Precision: float32 matches the float32 model to ~1e-4 in log-probability (with
TRITON_F32_DEFAULT=ieee, set below; vLLM's default TF32 attention was ~5e-2 off);
float16 is about twice as fast with ~1e-2 error at the 99th percentile; bfloat16 is
less accurate still. --check N measures it on your model.

$ python sample_vllm.py --model=out-toy-seq/hf --out_dir=out-toy-seq --num_samples=100000
$ python sample_vllm.py --model=out-toy-seq/hf --check=16 --num_samples=0   # accuracy only

vLLM is a separate install (pip install vllm); it pins its own PyTorch version, so a separate
virtual environment is easiest.
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, help='folder from export_hf.py')
ap.add_argument('--out_dir', default='', help='folder for samples.bin / samples_offsets.npy / meta.pkl')
ap.add_argument('--num_samples', type=int, default=1000, help='sequences to sample')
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
ap.add_argument('--split_name', default='samples', help='output split name (samples.bin / samples_offsets.npy)')
args = ap.parse_args()
if args.num_samples < 0 or args.check < 0 or args.max_new_tokens < 0 or args.top_k < 0 or args.chunk <= 0:
    raise SystemExit('num_samples/check/max_new_tokens/top_k must be >= 0 and chunk must be > 0')
if args.num_samples > 0 and not args.out_dir:
    raise SystemExit('--out_dir is required')
if args.num_samples == 0 and args.check == 0:
    raise SystemExit(0)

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
check_pad = 1 if (args.check > 0 and max_new < T) else 0
llm = LLM(model=args.model, skip_tokenizer_init=True, dtype=args.dtype, max_model_len=1 + max_new + check_pad,
          gpu_memory_utilization=args.gpu_mem, max_num_seqs=args.max_num_seqs, seed=args.seed,
          enable_prefix_caching=False, generation_config='vllm')
log(f"vLLM ready in {time.time() - t:.0f}s ({args.dtype})")
prompt = {'prompt_token_ids': [bos]}

def sampling(**kw):
    p = dict(temperature=args.temperature, top_p=args.top_p, max_tokens=max_new, detokenize=False)
    if eos is not None:
        p['stop_token_ids'] = [eos]
    if args.top_k:
        p['top_k'] = args.top_k
    return SamplingParams(**{**p, **kw})

def extract_seq(out):
    toks = list(out.token_ids)
    if out.finish_reason == 'stop' and eos is not None and (not toks or toks[-1] != eos):
        toks.append(eos)
    return [bos] + toks

if args.check:
    import torch
    from transformers import GPT2LMHeadModel
    gen = llm.generate([prompt] * args.check, sampling(), use_tqdm=False)
    seqs = [extract_seq(o.outputs[0])[:min(T, max_new + check_pad)] for o in gen]
    res = llm.generate([{'prompt_token_ids': s} for s in seqs],
                       SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)
    ref = GPT2LMHeadModel.from_pretrained(args.model).float().eval()
    diffs = []
    with torch.no_grad():
        for s, r in zip(seqs, res):
            lp = torch.log_softmax(ref(torch.tensor([s])).logits[0].float(), -1)
            diffs += [abs(r.prompt_logprobs[t][s[t]].logprob - lp[t - 1, s[t]].item()) for t in range(1, len(s))]
    if any(not math.isfinite(d) for d in diffs):
        raise SystemExit(f"check failed ({args.dtype}): non-finite log-probability difference")
    diffs.sort()
    if diffs:
        log(f"check ({args.dtype}, {len(seqs)} sequences, {len(diffs):,} tokens): |log-prob difference| "
            f"max {diffs[-1]:.1e}, p99 {diffs[int(0.99 * (len(diffs) - 1))]:.1e}")
    else:
        log(f"check ({args.dtype}, {len(seqs)} sequences): no non-prompt tokens to compare")

if args.num_samples > 0:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seqdata import write_split, load_meta, save_meta
    seqs, t0 = [], time.time()
    for c in range(0, args.num_samples, args.chunk):
        m = min(args.chunk, args.num_samples - c)
        for o in llm.generate([prompt] * m, sampling(), use_tqdm=False):
            seqs.append(np.array(extract_seq(o.outputs[0])))
        el = time.time() - t0
        log(f"{len(seqs):,}/{args.num_samples:,} sequences, {1000 * el / len(seqs):.2f} ms/sequence")
    os.makedirs(args.out_dir, exist_ok=True)
    dtype_out = write_split(args.out_dir, args.split_name, seqs, meta['vocab_size'])
    out_meta = load_meta(args.out_dir) if os.path.exists(os.path.join(args.out_dir, 'meta.pkl')) else {}
    out_meta.update(vocab_size=meta['vocab_size'], dtype=np.dtype(dtype_out).name)
    for k in ('bos_id', 'eos_id', 'pad_id'):
        if meta.get(k) is not None:
            out_meta[k] = meta[k]
    save_meta(args.out_dir, out_meta)
    lens = np.array([len(s) for s in seqs])
    ended = np.mean([s[-1] == eos for s in seqs]) if eos is not None else float('nan')
    log(f"wrote {args.out_dir}/{args.split_name}.bin: {len(seqs):,} sequences, mean length {lens.mean():.0f}, "
        f"{ended:.1%} ended with EOS")
