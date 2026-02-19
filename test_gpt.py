import torch
from model.gpt import GPT

model = GPT(
    vocab_size=32000,
    n_layers=16,
    d_model=512,
    n_heads=8
)

x = torch.randint(0, 32000, (2, 128))
y = model(x)

print("Input :", x.shape)
print("Output:", y.shape)
