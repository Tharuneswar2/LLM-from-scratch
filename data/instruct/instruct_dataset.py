# import numpy as np
# import torch
# from torch.utils.data import Dataset

# class InstructionDataset(Dataset):
#     def __init__(self, token_file, seq_len):
#         data = np.load(token_file)

#         self.tokens = torch.tensor(data["tokens"], dtype=torch.long)
#         self.loss_mask = torch.tensor(data["loss_mask"], dtype=torch.float)

#         self.seq_len = seq_len
#         self.num_sequences = len(self.tokens) // seq_len

#     def __len__(self):
#         return self.num_sequences

#     def __getitem__(self, idx):
#         start = idx * self.seq_len
#         end = start + self.seq_len

#         x = self.tokens[start:end]
#         y = self.tokens[start+1:end+1]
#         mask = self.loss_mask[start+1:end+1]

#         return x, y, mask


import numpy as np
import torch
from torch.utils.data import Dataset

class InstructionDataset(Dataset):
    def __init__(self, token_file, seq_len):
        self.tokens = np.load(token_file)
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len

        x = self.tokens[start:end]
        y = self.tokens[start + 1:end + 1]

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )
