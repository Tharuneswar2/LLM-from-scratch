import numpy as np

alpaca = np.load("data/instruct/tokens_alpaca.npy")
dolly = np.load("data/instruct/tokens_dolly.npy")

merged = np.concatenate([alpaca, dolly])
np.save("data/instruct/tokens_instruct_merged.npy", merged)

print("Total instruction tokens:", len(merged))
