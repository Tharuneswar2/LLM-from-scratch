from datasets import load_dataset
from tqdm import tqdm
import os

os.makedirs("data/raw", exist_ok=True)

dataset = load_dataset(
    "wikimedia/wikipedia",
    "20231101.en",   # recent snapshot
    split="train"
)

with open("data/raw/wiki.txt", "w", encoding="utf-8") as f:
    for item in tqdm(dataset):
        text = item["text"].strip()
        if len(text) > 200:
            f.write(text + "\n")
