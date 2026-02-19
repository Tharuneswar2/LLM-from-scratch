import torch
from model.attention import MultiHeadSelfAttention

B, T, C = 2, 16, 512

x = torch.randn(B, T, C)
attn = MultiHeadSelfAttention(d_model=512, n_heads=8)

y = attn(x)

print("Input shape :", x.shape)
print("Output shape:", y.shape)
