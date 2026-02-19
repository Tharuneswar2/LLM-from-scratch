import numpy as np
import sentencepiece as spm

SP_MODEL = "data/tokenizer/spm.model"
IN_FILE = "data/instruct/tokens_instruct_merged.npy"
OUT_FILE = "data/instruct/tokens_instruct_masked_stage3.npz"

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

tokens = np.load(IN_FILE)

loss_mask = np.zeros_like(tokens, dtype=np.float32)

# Token IDs
response_token_id = sp.encode("### Response:")[0]

# Mask EVERYTHING after "### Response:"
inside_response = False

for i, t in enumerate(tokens):
    if t == response_token_id:
        inside_response = True
        continue

    if inside_response:
        loss_mask[i] = 1.0

np.savez(
    OUT_FILE,
    tokens=tokens.astype(np.int32),
    loss_mask=loss_mask
)

print("✅ Stage-3 mask saved")
print("Tokens:", len(tokens))
print("Masked tokens:", int(loss_mask.sum()))
