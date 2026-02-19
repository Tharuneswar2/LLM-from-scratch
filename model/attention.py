import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Single projection for Q, K, V
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Causal mask will be created once
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(1024, 1024))
        )

    def forward(self, x):
        """
        x: (B, T, C)
        """
        B, T, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x)                      # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Apply causal mask
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))

        att = F.softmax(att, dim=-1)

        out = att @ v                          # (B, n_heads, T, head_dim)

        # Merge heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out)
