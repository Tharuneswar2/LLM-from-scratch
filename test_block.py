import torch
from model.block import TransformerBlock

B, T, C = 2, 16, 512

x = torch.randn(B, T, C)
block = TransformerBlock(d_model=512, n_heads=8)

y = block(x)

print("Input :", x.shape)
print("Output:", y.shape)
