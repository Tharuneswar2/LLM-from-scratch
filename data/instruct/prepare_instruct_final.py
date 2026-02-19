import json
import sentencepiece as spm
import numpy as np

sp = spm.SentencePieceProcessor()
sp.load("data/tokenizer/spm.model")

with open("data/instruct/alpaca_data.json") as f:
    data = json.load(f)

all_tokens = []
loss_masks = []

for item in data:
    text = (
        "### Instruction:\n"
        + item["instruction"].strip()
        + "\n\n### Response:\n"
        + item["output"].strip()
    )

    tokens = sp.encode(text)
    mask = [0] * len(tokens)

    resp_idx = text.find("### Response:")
    resp_token_idx = len(sp.encode(text[:resp_idx]))

    for i in range(resp_token_idx, len(mask)):
        mask[i] = 1

    all_tokens.extend(tokens + [sp.eos_id()])
    loss_masks.extend(mask + [0])

np.savez(
    "data/instruct/tokens_instruct_FINAL.npz",
    tokens=np.array(all_tokens, dtype=np.int32),
    loss_mask=np.array(loss_masks, dtype=np.float32)
)

print("✅ FINAL dataset saved")
print("Tokens:", len(all_tokens))
