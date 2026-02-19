import json
import sentencepiece as spm
import numpy as np
from tqdm import tqdm

SP_MODEL = "data/tokenizer/spm.model"
IN_FILE = "data/instruct/databricks-dolly-15k.jsonl"
OUT_FILE = "data/instruct/tokens_dolly.npy"

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

all_tokens = []

with open(IN_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f):
        item = json.loads(line)

        instr = item["instruction"].strip()
        ctx = item.get("context", "").strip()
        resp = item["response"].strip()

        # Filter low-quality samples
        if len(resp) < 40:
            continue

        # Light style control
        if "explain" in instr.lower():
            style = "Simple explanation for a beginner."
        elif "code" in instr.lower():
            style = "Correct and concise code with short explanation."
        else:
            style = "Helpful and clear response."

        text = (
            "### Instruction:\n"
            f"{instr}\n\n"
            "### Input:\n"
            f"{ctx}\n\n"
            "### Style:\n"
            f"{style}\n\n"
            "### Response:\n"
            f"{resp}\n"
        )

        tokens = sp.encode(text)
        all_tokens.extend(tokens)
        all_tokens.append(sp.eos_id())

np.save(OUT_FILE, np.array(all_tokens, dtype=np.int32))
print("Saved Dolly tokens:", len(all_tokens))
