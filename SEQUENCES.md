# Many short sequences: faster training and sampling

This fork adds a path for datasets made of **many separate, variable-length sequences**
(for example one sequence of event tokens per patient) instead of one long text stream.
The model and optimizer are nanoGPT's; the additions are about not wasting compute.

| file | what it does |
|---|---|
| `seqdata.py` | dataset format (`{split}.bin` + `{split}_offsets.npy` + `meta.pkl`) and three batch layouts: `pad`, `bucket`, `pack` |
| `train_seq.py` | trains on whole sequences per epoch; packing with a document attention mask; loss weighted per token over the whole optimizer step |
| `model.py` | `forward(..., pos=, block_mask=, reduction=)` for packed rows; `generate_fast()`: batched sampling with a key/value cache |
| `sample_seq.py` | sample many sequences with `generate_fast()` |
| `export_hf.py` | checkpoint → Hugging Face GPT-2 folder, with a logit check |
| `sample_vllm.py` | sample with vLLM from that folder (fastest) |
| `bench_seq.py` | training and sampling speed of every layout on your data's lengths, random weights |
| `data/toy_seq/prepare.py` | a synthetic dataset to try everything on |
| `data/jsonl_seq/prepare.py` | convert your own token-id lists (JSONL) |
| `tests/test_seq.py` | correctness checks |

## Why it is faster

**Training.** If most sequences are much shorter than the longest, padding every sequence
to `block_size` spends most of the compute on padding. Two fixes:

- `bucket`: batch sequences of similar length and pad only to the longest in the batch.
- `pack` (default): put several whole sequences in each row. A FlexAttention document mask
  keeps attention within each sequence and positions restart at 0 for each sequence, so the
  model computes exactly what it would with one sequence per row (`tests/test_seq.py`
  checks that the summed loss is identical for all three layouts). Almost every slot is a
  real token, and rows have a fixed shape, so `torch.compile` compiles once.

All three layouts weight every target token equally: the loss is summed and divided by the
number of target tokens in the whole optimizer step. (Averaging per micro-batch, as is common,
would give tokens in sparsely filled batches more weight, so changing the batch layout
would quietly change the objective.)

**Sampling.** `model.generate()` re-runs the whole sequence for every new token, one sequence
at a time. `generate_fast()` keeps a key/value cache, samples hundreds of sequences together
and drops finished ones from the batch. vLLM (`sample_vllm.py`) adds paged attention,
continuous batching and CUDA graphs on top.

`generate_fast()` draws from float64 probabilities: float32 `torch.multinomial` on CUDA
(PyTorch ≤ 2.15) oversamples tokens with probability around 1e-7 and almost never draws
tokens below 3e-8, which biases the rare tail when millions of tokens are generated.

## Usage

```
python data/toy_seq/prepare.py                       # or data/jsonl_seq/prepare.py for your data
python tests/test_seq.py                             # correctness checks (GPU)
python bench_seq.py --dataset=toy_seq                # speed of each layout on these lengths
python train_seq.py config/train_toy_seq.py          # train (pack + compile)
python sample_seq.py --out_dir=out-toy-seq --num_samples=10000
python export_hf.py --ckpt=out-toy-seq/ckpt.pt --out=out-toy-seq/hf
python sample_vllm.py --model=out-toy-seq/hf --n=100000 --out=out-toy-seq    # separate venv with vllm
```

Your data: one JSON object per line with a list of token ids starting with BOS and ending
with EOS, then
`python data/jsonl_seq/prepare.py --train=train.jsonl --val=val.jsonl --out=data/mine --bos_id=2 --eos_id=3`
and `--dataset=mine`.

Notes:
- `block_size` is the longest sequence in next-token targets; longer sequences are cut to
  their first `block_size + 1` tokens (the count is printed at start).
- `batch_size` counts rows. With `pack` each row holds `block_size / mean length` sequences
  on average, so use fewer rows (or less accumulation) than with `pad` for the same number
  of sequences per step.
- In `pack` mode attention-probability dropout is not applied (FlexAttention has none);
  residual and embedding dropout are.
- Samples are written in the dataset format; read them with `seqdata.Sequences(dir, 'samples')`.

## Measured speed

Laptop GPU (RTX PRO 3000 Blackwell, 12 GB), PyTorch 2.14, vLLM 0.33; `bench_seq.py` and
`sample_vllm.py --bench` on `data/toy_seq` (mean 728 targets per sequence, so 36% of a row
padded to 2,048 is real), 6 layers × 384, bfloat16 training. Each training layout runs at the
largest micro-batch that fits, about 64 sequences per optimizer step.

| training | micro-batch | real slots | target tokens/s | vs pad |
|---|---|---|---|---|
| pad | 24 | 35% | 111k | 1.0× |
| bucket | 24 | 93% | 309k | 2.8× |
| pack | 24 | 100% | 341k | 3.1× |
| pack + compile | 32 | 100% | 432k | 3.9× |

| sampling (forced lengths, mean ~725) | ms / sequence | vs generate() |
|---|---|---|
| `model.generate()`, one at a time, float32 | 1,459 | 1× |
| `generate_fast()`, float32 | 41 | 36× |
| `generate_fast()`, bfloat16 | 19 | 75× |
| vLLM, float32 | 30 | 48× |
| vLLM, float16 | 12 | 122× |

Accuracy: the Hugging Face export gives logits identical to the nanoGPT model (max
difference 0 on random inputs); vLLM float32 log-probabilities differ from it by at most
1.2e-5 (`--check`). Samples from `generate_fast()` and vLLM agree (same model, 2,048 vs 4,096
samples: mean length 1,306 vs 1,289, 55% vs 56% ending with EOS).

The gains depend on the length distribution: the more padding `pad` wastes, the more
`bucket` and `pack` gain. Run `bench_seq.py` on your own data to see.
