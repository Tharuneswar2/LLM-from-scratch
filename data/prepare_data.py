import sentencepiece as spm
import numpy as np
from tqdm import tqdm
import os

os.makedirs("data/processed", exist_ok=True)

sp = spm.SentencePieceProcessor()
sp.load("data/tokenizer/spm.model")

CHUNK_SIZE = 1_000_000   # tokens per file (safe)
buffer = []
file_idx = 0
total_tokens = 0

print("Tokenizing Wikipedia safely (chunked)...")

with open("data/raw/wiki.txt", "r", encoding="utf-8") as f:
    for line in tqdm(f):
        line = line.strip()
        if not line:
            continue

        tokens = sp.encode(line)
        buffer.extend(tokens)
        total_tokens += len(tokens)

        if len(buffer) >= CHUNK_SIZE:
            out_path = f"data/processed/tokens_{file_idx}.npy"
            np.save(out_path, np.array(buffer, dtype=np.int32))
            print(f"Saved {out_path} ({len(buffer)} tokens)")
            buffer.clear()
            file_idx += 1

# Save remaining tokens
if buffer:
    out_path = f"data/processed/tokens_{file_idx}.npy"
    np.save(out_path, np.array(buffer, dtype=np.int32))
    print(f"Saved {out_path} ({len(buffer)} tokens)")

print(f"Done. Total tokens: {total_tokens:,}")
