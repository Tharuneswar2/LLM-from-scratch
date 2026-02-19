import torch
from torch.utils.data import Dataset
import numpy as np
import glob

class LMDataset(Dataset):
    def __init__(self, data_dir, seq_len=1024, max_files=30):
        self.seq_len = seq_len

        self.files = sorted(glob.glob(f"{data_dir}/tokens_*.npy"))[:max_files]

        self.samples = []  # (file_path, start_idx)

        for file_path in self.files:
            tokens = np.load(file_path, mmap_mode="r")
            n_tokens = len(tokens)

            # We need seq_len + 1 tokens
            max_start = n_tokens - (seq_len + 1)
            if max_start <= 0:
                continue

            for start in range(0, max_start, seq_len):
                self.samples.append((file_path, start))

        print(f"Using {len(self.files)} files")
        print(f"Total training sequences: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, start = self.samples[idx]

        tokens = np.load(file_path, mmap_mode="r")

        x = tokens[start : start + self.seq_len]
        y = tokens[start + 1 : start + self.seq_len + 1]

        # These asserts should NEVER fail now
        assert len(x) == self.seq_len
        assert len(y) == self.seq_len

        # .copy() removes the mmap warning safely
        return (
            torch.from_numpy(x.copy()).long(),
            torch.from_numpy(y.copy()).long()
        )
