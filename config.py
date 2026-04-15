import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
block_size = 8
batch_size = 32
max_iters = 3000
eval_interval = 300
lr = 1e-2
eval_iters = 200


#Dataset specific
vocab_size = 65
