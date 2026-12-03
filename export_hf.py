"""
Convert a nanoGPT checkpoint (train.py or train_seq.py) to a Hugging Face GPT-2 folder,
which transformers and vLLM can load, and check that both give the same logits.

The architectures are the same up to layout:
  - nn.Linear [out, in] weights become GPT-2 Conv1D [in, out] weights;
  - with bias=False the GPT-2 biases (Linear and LayerNorm) are set to zero;
  - nn.GELU() is the exact GELU, so activation_function="gelu" (GPT-2's default,
    "gelu_new", is the tanh approximation and would change the model);
  - wte and lm_head are tied in both.
The position table gets one extra, never-used row (n_positions = block_size + 1), so
vLLM can generate block_size + 1 tokens in all, as generate_fast() does: the last
sampled token is never fed back in, so that row is never read.

$ python export_hf.py --ckpt=out-toy-seq/ckpt.pt --out=out-toy-seq/hf
"""
import argparse
import json
import math
import os

import torch

from model import GPT, GPTConfig

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', default='out-seq/ckpt.pt', help='nanoGPT checkpoint path')
ap.add_argument('--out', required=True, help='output Hugging Face folder')
ap.add_argument('--tol', type=float, default=1e-3, help='max allowed |logit diff| vs nanoGPT')
cli = ap.parse_args()
ckpt, out, tol = cli.ckpt, cli.out, cli.tol

from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402

ck = torch.load(ckpt, map_location='cpu', weights_only=False)
args = dict(ck['model_args'], dropout=0.0)
meta = ck.get('meta') or {}
sd = {k.removeprefix('module.').removeprefix('_orig_mod.'): v.float() for k, v in ck['model'].items()
      if not k.endswith('.attn.bias')}
C, L, T, V = args['n_embd'], args['n_layer'], args['block_size'], args['vocab_size']

hf_sd = {'transformer.wte.weight': sd['transformer.wte.weight'],
         'transformer.wpe.weight': torch.cat([sd['transformer.wpe.weight'], torch.zeros(1, C)])}
def bias_or_zeros(key, n):
    return sd[key] if key in sd else torch.zeros(n)
for i in range(L):
    p = f'transformer.h.{i}.'
    for ln in ('ln_1', 'ln_2'):
        hf_sd[p + ln + '.weight'] = sd[p + ln + '.weight']
        hf_sd[p + ln + '.bias'] = bias_or_zeros(p + ln + '.bias', C)
    for name in ('attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'):
        w = sd[p + name + '.weight']
        hf_sd[p + name + '.weight'] = w.t().contiguous()
        hf_sd[p + name + '.bias'] = bias_or_zeros(p + name + '.bias', w.shape[0])
hf_sd['transformer.ln_f.weight'] = sd['transformer.ln_f.weight']
hf_sd['transformer.ln_f.bias'] = bias_or_zeros('transformer.ln_f.bias', C)

cfg = GPT2Config(vocab_size=V, n_positions=T + 1, n_embd=C, n_layer=L, n_head=args['n_head'],
                 n_inner=4 * C, activation_function='gelu', resid_pdrop=0.0, embd_pdrop=0.0,
                 attn_pdrop=0.0, layer_norm_epsilon=1e-5, tie_word_embeddings=True,
                 bos_token_id=meta.get('bos_id'), eos_token_id=meta.get('eos_id'),
                 pad_token_id=meta.get('pad_id'))
hf = GPT2LMHeadModel(cfg)
missing, unexpected = hf.load_state_dict(hf_sd, strict=False)
missing = [k for k in missing if k != 'lm_head.weight' and not k.endswith(('.attn.bias', '.attn.masked_bias'))]
assert not missing and not unexpected, (missing, unexpected)
hf.tie_weights()
hf.eval()

ref = GPT(GPTConfig(**args))
ref.load_state_dict(sd)
ref.eval()
torch.manual_seed(0)
worst = 0.0
with torch.no_grad():
    for b, t in ((4, 64), (2, 512), (1, T)):
        ids = torch.randint(0, V, (b, min(t, T)))
        # passing (ignored) targets makes nanoGPT return logits for every position
        a = ref(ids, torch.full_like(ids, -1), reduction='sum')[0]
        h = hf(ids).logits
        if not (torch.isfinite(a).all() and torch.isfinite(h).all()):
            raise SystemExit("logit check failed: non-finite logits; not saving")
        d = (a - h).abs().max().item()
        if math.isnan(d) or d > worst:
            worst = d
print(f"max |logit diff| nanoGPT vs GPT-2 (float32, random ids): {worst:.2e}")
if not worst <= tol:
    raise SystemExit(f"logit check failed (tol {tol}); not saving")

os.makedirs(out, exist_ok=True)
hf.save_pretrained(out)
gc = os.path.join(out, 'generation_config.json')
if os.path.exists(gc):
    os.remove(gc)  # sampling settings are passed explicitly
info = dict(source=os.path.abspath(ckpt), block_size=T, n_positions=T + 1, vocab_size=V,
            bos_id=meta.get('bos_id'), eos_id=meta.get('eos_id'), pad_id=meta.get('pad_id'),
            val_loss=ck.get('val_loss', ck.get('best_val_loss')), logit_check_max_abs_diff=worst)
with open(os.path.join(out, 'nanogpt_meta.json'), 'w') as f:
    json.dump(info, f, indent=2, default=float)
print(f"wrote {out}")
