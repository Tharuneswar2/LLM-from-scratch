import numpy as np
import sentencepiece as spm

SP_MODEL = "data/tokenizer/spm.model"
IN_FILE = "data/instruct/tokens_instruct_merged.npy"
OUT_FILE = "data/instruct/tokens_instruct_masked.npz"

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

tokens = np.load(IN_FILE)
tokens = tokens.astype(np.int32)

loss_mask = np.zeros(len(tokens), dtype=np.float32)

# Tokenize markers ONCE
RESP_TOKENS = sp.encode("### Response:")
INST_TOKENS = sp.encode("### Instruction:")

i = 0
while i < len(tokens) - len(RESP_TOKENS):
    # Find "### Response:"
    if tokens[i:i+len(RESP_TOKENS)].tolist() == RESP_TOKENS:
        start = i + len(RESP_TOKENS)
        j = start

        # Mask until next "### Instruction:" or end
        while j < len(tokens) - len(INST_TOKENS):
            if tokens[j:j+len(INST_TOKENS)].tolist() == INST_TOKENS:
                break
            loss_mask[j] = 1.0
            j += 1

        i = j
    else:
        i += 1

np.savez(
    OUT_FILE,
    tokens=tokens,
    loss_mask=loss_mask
)

print("✅ Saved masked instruction tokens:", len(tokens))
print("✅ Masked tokens:", int(loss_mask.sum()))
