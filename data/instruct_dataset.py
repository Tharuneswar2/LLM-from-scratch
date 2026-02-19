# data/instruct_dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset

class InstructDataset(Dataset):
    def __init__(self, token_file, seq_len=1024):
        self.tokens = np.load(token_file)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.tokens) - self.seq_len

    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.seq_len]
        y = self.tokens[idx + 1 : idx + self.seq_len + 1]

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )
