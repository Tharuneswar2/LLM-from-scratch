import torch
import torch.nn as nn
from model.block import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length=1024,
        d_model=512,
        n_heads=8,
        n_layers=16,
    ):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)

        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.context_length = context_length

    def forward(self, idx):
        """
        idx: (B, T)
        """
        B, T = idx.shape
        assert T <= self.context_length

        positions = torch.arange(0, T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.head(x)
        return logits
