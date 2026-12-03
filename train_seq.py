"""
Train a GPT on a dataset of many separate, variable-length sequences (see seqdata.py),
e.g. one sequence of event tokens per patient. Same model and optimizer as train.py;
what differs is the data:

- every sequence is seen whole once per epoch (train.py takes random windows of one
  long token stream);
- whole sequences are packed into rows with varlen FlashAttention-2 (cu_seqlens), so no
  compute goes to padding and rows stay a fixed shape for torch.compile;
- the loss is averaged over all target tokens in the optimizer step, so every token has
  the same weight however full each micro-batch is;
- validation loss is computed over the whole validation split, weighted by tokens.

Single GPU:
$ python train_seq.py config/train_toy_seq.py
DDP on 2 GPUs:
$ torchrun --standalone --nproc_per_node=2 train_seq.py config/train_toy_seq.py
"""

import os
import time
import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT
from seqdata import Sequences, load_meta, plan_pack, collate, n_targets

# -----------------------------------------------------------------------------
# default config values
# I/O
out_dir = 'out-seq'
log_interval = 10 # optimizer steps
eval_interval = 0 # optimizer steps between evaluations; 0 = at the end of every epoch
eval_train_seqs = 5000 # training sequences for the train loss estimate (0 = skip)
eval_val_seqs = 0 # validation sequences to evaluate (0 = all)
always_save_checkpoint = False # if False, ckpt.pt is only written when val loss improves
init_from = 'scratch' # 'scratch' or 'resume'
# wandb logging
wandb_log = False
wandb_project = 'seq'
wandb_run_name = 'gpt'
# data
dataset = 'toy_seq'
batch_size = 16 # packed rows per micro-batch (each row holds several sequences)
gradient_accumulation_steps = 4
block_size = 2048 # longest sequence (in next-token targets); longer ones are cut
pack_pool = 4096 # sequences per packing pool
# model
n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.0 # attention-probability dropout is not applied on CUDA fp16/bf16 (varlen_attn)
bias = False
# adamw optimizer
learning_rate = 3e-4
max_epochs = 10
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
# learning rate decay settings (cosine over all epochs, with warmup)
decay_lr = True
warmup_iters = 200
min_lr = 3e-5
# DDP settings
backend = 'nccl'
# system
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True
seed = 1337
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    if 'cuda' in device:
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
    init_process_group(backend=backend)
    master_process = ddp_rank == 0
    assert gradient_accumulation_steps > 0 and gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    assert gradient_accumulation_steps > 0
    master_process = True
    ddp_rank, ddp_world_size = 0, 1

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed + ddp_rank)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# data
data_dir = os.path.join('data', dataset)
meta = load_meta(data_dir)
train_data = Sequences(data_dir, 'train')
val_data = Sequences(data_dir, 'val')

# init (before dataset stats so resume syncs block_size)
iter_num = 0
epoch = 0
start_step = 0
best_val_loss = 1e9
checkpoint = None
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=meta['vocab_size'], dropout=dropout)
if init_from == 'scratch':
    model = GPT(GPTConfig(**model_args))
elif init_from == 'resume':
    if master_process:
        print(f"Resuming training from {out_dir}")
    checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint['model_args'][k]
        if k in config:
            config[k] = model_args[k]
    block_size = model_args['block_size']
    assert meta['vocab_size'] <= model_args['vocab_size'], (
        f"dataset vocab_size ({meta['vocab_size']}) exceeds checkpoint vocab_size ({model_args['vocab_size']})"
    )
    model = GPT(GPTConfig(**model_args))
    state_dict = {k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()}
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    epoch = checkpoint.get('resume_epoch', checkpoint['epoch'] + 1)
    start_step = checkpoint.get('resume_step', 0)
    best_val_loss = checkpoint['best_val_loss']
else:
    raise ValueError(f"init_from must be 'scratch' or 'resume', not {init_from!r}")

assert len(train_data) > 0, f"no training sequences in {data_dir}"
train_targets = n_targets(train_data.lengths, block_size)
tok_per_epoch = int(train_targets.sum())
cut = int((train_data.lengths > block_size + 1).sum())
if master_process:
    print(f"train: {len(train_data):,} sequences, {tok_per_epoch:,} target tokens per epoch "
          f"(mean {tok_per_epoch / len(train_data):.0f}); {cut:,} sequences cut to block_size + 1 = {block_size + 1}")
    print(f"val: {len(val_data):,} sequences")

def to_device(a):
    t = torch.from_numpy(a)
    if device_type == 'cuda':
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)

def batches(seqs, plan):
    """Yield (X, Y, pos, cu_seqlens, n_target_tokens) on the device."""
    for b in plan:
        X, Y, P, cu = collate(seqs, b, batch_size, block_size)
        n = int((Y >= 0).sum())
        X, Y, P, cu = map(to_device, (X, Y, P, cu))
        if compile:
            torch._dynamo.mark_dynamic(cu, 0)
        yield X, Y, P, cu, n

def epoch_plan(epoch):
    """This rank's micro-batches for one epoch, a whole number of optimizer steps."""
    rng = np.random.default_rng(seed + epoch)   # same on every rank, then split
    plan = plan_pack(train_data.lengths, batch_size, block_size, rng, pool=pack_pool)
    per_step = gradient_accumulation_steps * ddp_world_size
    assert len(plan) >= per_step, (
        f"epoch {epoch} has only {len(plan)} micro-batches, need at least {per_step} "
        f"(reduce batch_size or gradient_accumulation_steps)"
    )
    plan = plan[:len(plan) // per_step * per_step]
    return plan[ddp_rank::ddp_world_size]

model.to(device)
scaler = torch.amp.GradScaler(device_type, enabled=(device_type == 'cuda' and dtype == 'float16'))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
    if scaler.is_enabled() and checkpoint.get('scaler'):
        scaler.load_state_dict(checkpoint['scaler'])
checkpoint = None

if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank] if device_type == 'cuda' else None)
raw_model = model.module if ddp else model

# iterations per epoch (from epoch 0's plan; later epochs differ by a few at most)
iters_per_epoch = len(epoch_plan(0)) // gradient_accumulation_steps
max_iters = max_epochs * iters_per_epoch
if master_process:
    print(f"packed training: {iters_per_epoch:,} optimizer steps per epoch, {max_iters:,} in all")

@torch.no_grad()
def evaluate(seqs, n_max):
    """Token-weighted mean loss over the first n_max sequences (0 = all)."""
    raw_model.eval()
    lengths = seqs.lengths if not n_max else seqs.lengths[:n_max]
    plan = plan_pack(lengths, batch_size, block_size, np.random.default_rng(0),
                     pool=pack_pool, shuffle=False)
    plan = plan[ddp_rank::ddp_world_size]
    stats = torch.zeros(2, device=device, dtype=torch.float64)
    for X, Y, P, cu, n in batches(seqs, plan):
        with ctx:
            _, loss = raw_model(X, Y, pos=P, cu_seqlens=cu, reduction='sum')
        stats[0] += loss.double()
        stats[1] += n
    if ddp:
        dist.all_reduce(stats)
    raw_model.train()
    return stats[0].item() / stats[1].item() if stats[1].item() > 0 else float('nan')

def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, decay_ratio)))
    return min_lr + coeff * (learning_rate - min_lr)

last_eval_iter = iter_num

def eval_and_checkpoint(resume_epoch, resume_step):
    global best_val_loss, last_eval_iter
    last_eval_iter = iter_num
    t = time.time()
    train_loss = evaluate(train_data, eval_train_seqs) if eval_train_seqs else float('nan')
    val_loss = evaluate(val_data, eval_val_seqs)
    if master_process:
        print(f"epoch {epoch} step {iter_num}: train loss {train_loss:.4f}, val loss {val_loss:.4f} "
              f"({time.time() - t:.0f}s)")
        if wandb_log:
            wandb.log({"iter": iter_num, "epoch": epoch, "train/loss": train_loss, "val/loss": val_loss})
        log_path = os.path.join(out_dir, 'log.csv')
        write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
        with open(log_path, 'a') as f:
            if write_header:
                f.write("epoch,iter,train_loss,val_loss\n")
            f.write(f"{epoch},{iter_num},{train_loss:.6f},{val_loss:.6f}\n")
        if val_loss < best_val_loss or always_save_checkpoint:
            best_val_loss = min(best_val_loss, val_loss) if not math.isnan(val_loss) else best_val_loss
            checkpoint = {
                'model': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'model_args': model_args,
                'iter_num': iter_num,
                'epoch': epoch,
                'resume_epoch': resume_epoch,
                'resume_step': resume_step,
                'best_val_loss': best_val_loss,
                'val_loss': val_loss,
                'config': config,
                'meta': meta,
            }
            print(f"saving checkpoint to {out_dir}")
            ckpt_path = os.path.join(out_dir, 'ckpt.pt')
            tmp_path = ckpt_path + '.tmp'
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, ckpt_path)
    if ddp:
        dist.barrier()

if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# training loop
while epoch < max_epochs:
    plan = epoch_plan(epoch)
    n_steps = len(plan) // gradient_accumulation_steps
    if start_step >= n_steps:
        start_step = 0
        epoch += 1
        continue
    step_offset, start_step = start_step, 0
    t0 = time.time()
    tokens_since_log = 0
    for step in range(step_offset, n_steps):
        lr = get_lr(iter_num) if decay_lr else learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        step_plan = plan[step * gradient_accumulation_steps:(step + 1) * gradient_accumulation_steps]
        # every target token in the step (all ranks) gets the same weight
        n_local = int(sum(train_targets[i] for b in step_plan for r in b for i in r))
        n_step = n_local
        if ddp:  # (a sync point; single-GPU runs avoid it)
            n_t = torch.tensor(n_local, device=device, dtype=torch.float64)
            dist.all_reduce(n_t)
            n_step = n_t.item()
        # DDP averages gradients over ranks, so scale by world size to get a plain sum
        scale = ddp_world_size / max(n_step, 1)
        loss_sum = torch.zeros((), device=device)
        for micro_step, (X, Y, P, cu, n) in enumerate(batches(train_data, step_plan)):
            if ddp:
                model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
            with ctx:
                _, loss = model(X, Y, pos=P, cu_seqlens=cu, reduction='sum')
            scaler.scale(loss * scale).backward()
            loss_sum += loss.detach().float()
            tokens_since_log += n
        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        iter_num += 1

        if iter_num % log_interval == 0 and master_process:
            lossf = loss_sum.item() / max(n_local, 1)  # this step, this rank's micro-batches
            dt = time.time() - t0
            print(f"epoch {epoch} iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, "
                  f"{tokens_since_log * ddp_world_size / dt:,.0f} target tokens/s")
            if wandb_log:
                wandb.log({"iter": iter_num, "train/step_loss": lossf, "lr": lr})
            t0, tokens_since_log = time.time(), 0
        if eval_interval and iter_num % eval_interval == 0:
            t_eval = time.time()
            next_ep, next_st = (epoch + 1, 0) if step + 1 >= n_steps else (epoch, step + 1)
            eval_and_checkpoint(next_ep, next_st)
            t0 += time.time() - t_eval
    if not eval_interval:
        eval_and_checkpoint(epoch + 1, 0)
    epoch += 1

if eval_interval and iter_num != last_eval_iter:
    eval_and_checkpoint(epoch, 0)

if ddp:
    destroy_process_group()
