# train a small GPT on the synthetic sequences from data/toy_seq/prepare.py
# $ python data/toy_seq/prepare.py && python train_seq.py config/train_toy_seq.py

out_dir = 'out-toy-seq'
dataset = 'toy_seq'
batch_mode = 'pack'
batch_size = 16
gradient_accumulation_steps = 2
block_size = 2048

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.0

learning_rate = 1e-3
max_epochs = 2
warmup_iters = 100
min_lr = 1e-4
log_interval = 20
