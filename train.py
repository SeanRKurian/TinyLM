import torch
from config import *
from data import *
from model import BigramLanguageModel
model = BigramLanguageModel(vocab_size)

m = model.to(device)

optim = torch.optim.AdamW(m.parameters(), lr)

for i in range(max_iters):
    optim.zero_grad(set_to_none = True)
    xb, yb = get_batch("train")
    logits, loss = m(xb, yb)
    loss.backward()
    optim.step()
    if i % eval_interval == 0:
        print(f"Loss for epoch {i}")
        print(loss.item())


context = torch.zeros((1,1), dtype = torch.long, device=device)

out = m.generate(context, max_new_tokens = 100)[0].tolist()

print(decode(out, itos))
