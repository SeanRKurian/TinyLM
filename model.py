import torch
import torch.nn as nn
from torch.nn import functional as F


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding_table = nn.Embedding(vocab_size, vocab_size)
    def forward(self, idx, targets=None):
        logits = self.embedding_table(idx)
        if targets == None:
            loss = None
        else:
            B,T,C = logits.shape
            loss = F.cross_entropy(logits.view(B*T,C), targets.view(B*T))

        return logits, loss
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits = self(idx)[0]
            logits = logits[:, -1, :]
            scores = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(scores, num_samples=1)
            idx = torch.cat((idx, next_token), dim = 1)
        return idx
