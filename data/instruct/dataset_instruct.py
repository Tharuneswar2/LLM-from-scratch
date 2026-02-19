import torch
from torch.utils.data import Dataset
import numpy as np

class InstructionDataset(Dataset):
    def __init__(self, token_file, seq_len=256):
        data = np.load(token_file)

        self.tokens = data["tokens"]
        self.loss_mask = data["loss_mask"]
        self.seq_len = seq_len

        assert len(self.tokens) == len(self.loss_mask)

        # IMPORTANT FIX
        self.num_sequences = (len(self.tokens) - 1) // seq_len

        print(f"[INSTRUCT] Tokens: {len(self.tokens)}")
        print(f"[INSTRUCT] Sequences: {self.num_sequences}")

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1

        tokens = self.tokens[start:end]
        mask = self.loss_mask[start:end]

        if len(tokens) < self.seq_len + 1:
            pad = self.seq_len + 1 - len(tokens)
            tokens = np.pad(tokens, (0, pad))
            mask = np.pad(mask, (0, pad))

        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        loss_mask = torch.tensor(mask[1:], dtype=torch.float32)

        return x, y, loss_mask
