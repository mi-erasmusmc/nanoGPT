# Many short sequences: faster training and sampling

This fork adds a path for datasets made of **many separate, variable-length sequences**
(for example one sequence of event tokens per patient) instead of one long text stream.
The model and optimizer are nanoGPT's; the additions are about not wasting compute.

| file | what it does |
|---|---|
| `seqdata.py` | dataset format (`{split}.bin` + `{split}_offsets.npy` + `meta.pkl`) and sequence packing |
| `train_seq.py` | trains on whole sequences per epoch; packs sequences with FlashAttention-2 `varlen_attn`; token-weighted loss |
| `model.py` | `forward(..., pos=, cu_seqlens=, reduction=)` for packed rows; `generate_fast()`: batched KV-cache sampler |
| `sample_seq.py` | sample many sequences with `generate_fast()` |
| `export_hf.py` | checkpoint → Hugging Face GPT-2 folder, with a logit check |
| `sample_vllm.py` | sample with vLLM from that folder (fastest) |
| `config/train_toy_seq.py` | small training config for `data/toy_seq` |
| `data/toy_seq/prepare.py` | a synthetic dataset to try everything on |
| `data/jsonl_seq/prepare.py` | convert your own token-id lists (JSONL) |
| `tests/test_seq.py` | correctness checks |

## Why it is faster

**Training.** If most sequences are much shorter than the longest, padding every sequence
to `block_size` spends most of the compute on padding. Instead, `train_seq.py` packs
several whole sequences into each row of length `block_size`: PyTorch's native
FlashAttention-2 `varlen_attn` (`cu_seqlens`) keeps attention within each sequence and
positions restart at 0 for each sequence, so the model computes exactly what it would
with one sequence per row (`tests/test_seq.py` checks that the summed loss is identical).
Almost every slot is a real token, and rows have a fixed shape, so `torch.compile` compiles once.

The loss is summed and divided by the number of target tokens in the whole optimizer step
(across all micro-batches and DDP ranks), so every target token has the same weight however
full each micro-batch is.

**Sampling.** `model.generate()` re-runs the whole sequence for every new token, one sequence
at a time. `generate_fast()` keeps a key/value cache, samples hundreds of sequences together
and drops finished ones from the batch. vLLM (`sample_vllm.py`) adds paged attention,
continuous batching and CUDA graphs on top.

`generate_fast()` draws from float64 probabilities: float32 `torch.multinomial` on CUDA
(PyTorch ≤ 2.15) oversamples tokens with probability around 1e-7 and almost never draws
tokens below 3e-8, which biases the rare tail when millions of tokens are generated.

## Usage

Requires PyTorch ≥ 2.10 for native CUDA `varlen_attn` (older PyTorch, `float32`, and CPU
fall back to masked SDPA). `export_hf.py` needs `transformers`;
`sample_vllm.py` needs `vllm` (easiest in a separate virtual environment since vLLM pins its own PyTorch).

```
python data/toy_seq/prepare.py                       # or data/jsonl_seq/prepare.py for your data
python tests/test_seq.py                             # correctness checks (GPU)
python train_seq.py config/train_toy_seq.py          # train (packed + compiled)

# Option A: sample directly in PyTorch
python sample_seq.py --out_dir=out-toy-seq --num_samples=10000

# Option B: export to Hugging Face and sample with vLLM (fastest)
python export_hf.py --ckpt=out-toy-seq/ckpt.pt --out=out-toy-seq/hf
python sample_vllm.py --model=out-toy-seq/hf --out_dir=out-toy-seq --num_samples=100000 --split_name=samples_vllm
```

Your data: one JSON object per line with a token-id list starting with BOS and ending with EOS,
e.g. `{"tokens": [2, 517, 88, 3]}` (override the field name with `--key`), then
`python data/jsonl_seq/prepare.py --train=train.jsonl --val=val.jsonl --out=data/mine --bos_id=2 --eos_id=3`
and `--dataset=mine`.

Notes:
- `block_size` is the longest sequence in next-token targets; longer sequences are cut to
  their first `block_size + 1` tokens (the count is printed at start).
- `batch_size` counts packed rows. Each row holds `block_size / mean length` sequences
  on average, so use fewer rows (or less accumulation) than with one-sequence-per-row
  batching for the same number of sequences per step.
- On CUDA `bfloat16`/`float16`, attention-probability dropout is not applied (`varlen_attn`
  has none); residual and embedding dropout are.
- Samples are written in the dataset format (including `meta.pkl`); read them with
  `seqs = seqdata.Sequences(out_dir, 'samples'); seqs[0]`.

## Measured speed

Laptop GPU (RTX PRO 3000 Blackwell, 12 GB), PyTorch 2.14, vLLM 0.33, on `data/toy_seq`
(mean 728 targets per sequence, so 36% of a row padded to 2,048 is real), 6 layers × 384,
bfloat16 training (~64 sequences per optimizer step):

| training | target tokens/s | vs padded baseline |
|---|---:|---:|
| padded baseline | 111k | 1.0× |
| packed | 341k | 3.1× |
| packed + `torch.compile` | 432k | 3.9× |

| sampling (mean ~725 tokens/seq) | ms / sequence | vs `generate()` |
|---|---:|---:|
| `model.generate()`, one at a time, float32 | 1,459 | 1× |
| `generate_fast()`, float32 | 41 | 36× |
| `generate_fast()`, bfloat16 | 19 | 75× |
| vLLM, float32 | 30 | 48× |
| vLLM, float16 | 12 | 122× |

Accuracy: the Hugging Face export gives logits identical to the nanoGPT model (max
difference 0 on random inputs); vLLM float32 log-probabilities differ from it by at most
1.2e-5 (`sample_vllm.py --check`). Samples from `generate_fast()` and vLLM agree (same model, 2,048 vs 4,096
samples: mean length 1,306 vs 1,289, 55% vs 56% ending with EOS).
