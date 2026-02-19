import numpy as np
import glob
import os
import sentencepiece as spm
from tqdm import tqdm

SRC_DIR = "data/processed"
DST_DIR = "data/processed_en"
SP_MODEL = "data/tokenizer/spm.model"

os.makedirs(DST_DIR, exist_ok=True)

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

def english_ratio(text):
    ascii_chars = sum(c.isascii() for c in text)
    return ascii_chars / max(1, len(text))

files = glob.glob(f"{SRC_DIR}/tokens_*.npy")

kept = 0

for path in tqdm(files):
    tokens = np.load(path, mmap_mode="r")

    if len(tokens) < 2048:
        continue

    sample = tokens[:2000].tolist()
    text = sp.decode(sample)

    if english_ratio(text) >= 0.85:
        out_path = os.path.join(DST_DIR, os.path.basename(path))
        np.save(out_path, tokens)
        kept += 1

print(f"Kept {kept}/{len(files)} files ({kept/len(files):.2%})")
