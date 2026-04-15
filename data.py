import torch
from config import *

def load_data():
    with open("input.txt") as f:
        return f.read()

def get_vocab(text):
    charset = sorted(set(text))
    stoi = {charset[i] : i for i in range(len(charset))}
    itos = {i : charset[i] for i in range(len(charset))}
    return charset, stoi, itos

def encode(s, stoi):
    return torch.tensor([stoi[ch] for ch in s])

def decode(l, itos):
    return "".join([itos[i] for i in l])
    

text = load_data()
chars, stoi, itos = get_vocab(text)
data = encode(text, stoi)
index = int(data.shape[0]*0.9)
train_data = data[:index]
val_data = data[index:]
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(0, len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x,y

# xb, yb = get_batch("train")
# print("inputs:")
# print(xb.shape)
# print(xb)
# print("targets:")
# print(yb.shape)
# print(yb)
