from datasets import load_dataset
import sentencepiece as spm
import os

# -------- paths --------
OUT_PATH = "data/instruct/dolly.txt"
SP_MODEL = "data/tokenizer/spm.model"

os.makedirs("data/instruct", exist_ok=True)

# -------- load dataset --------
ds = load_dataset("databricks/databricks-dolly-15k", split="train")

# -------- load tokenizer --------
sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

kept = 0

with open(OUT_PATH, "w", encoding="utf-8") as f:
    for item in ds:
        instr = item["instruction"].strip()
        ctx = item["context"].strip()
        resp = item["response"].strip()

        if len(resp) < 50 or len(instr) < 10:
            continue

        text = f"### Instruction:\n{instr}\n\n"

        if ctx:
            text += f"### Input:\n{ctx}\n\n"

        text += f"### Response:\n{resp}\n\n<|endofinstruction|>\n\n"

        f.write(text)
        kept += 1

print(f"Saved {kept} Dolly instruction samples")
