import numpy as np
import sentencepiece as spm

SP_MODEL = "data/tokenizer/spm.model"
IN_FILE = "data/instruct/tokens_instruct_merged.npy"
OUT_FILE = "data/instruct/tokens_instruct_masked_stage5.npz"

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

tokens = np.load(IN_FILE)
loss_mask = np.zeros_like(tokens, dtype=np.float32)

RESP = sp.encode("### Response:")[0]
INST = sp.encode("### Instruction:")[0]

inside_response = False

for i, t in enumerate(tokens):
    if t == RESP:
        inside_response = True
        continue

    if t == INST:
        inside_response = False

    if inside_response:
        loss_mask[i] = 1.0

np.savez(
    OUT_FILE,
    tokens=tokens.astype(np.int32),
    loss_mask=loss_mask
)

print("✅ Stage-5 mask saved")
print("Masked tokens:", int(loss_mask.sum()))
