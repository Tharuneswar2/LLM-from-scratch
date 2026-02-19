import numpy as np
import sentencepiece as spm

SP_MODEL = "data/tokenizer/spm.model"
IN_FILE = "data/instruct/tokens_instruct_merged.npy"
OUT_FILE = "data/instruct/tokens_instruct_masked_stage4.npz"

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

tokens = np.load(IN_FILE)
tokens = tokens.astype(np.int32)

loss_mask = np.zeros_like(tokens, dtype=np.float32)

# Token sequences (NOT single tokens)
response_tokens = sp.encode("### Response:")
eos_token = sp.eos_id()

i = 0
while i < len(tokens) - len(response_tokens):
    # Detect "### Response:"
    if tokens[i:i+len(response_tokens)].tolist() == response_tokens:
        start = i + len(response_tokens)
        j = start

        # Mask until EOS
        while j < len(tokens) and tokens[j] != eos_token:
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

print("✅ Stage-4 mask saved")
print("Total tokens:", len(tokens))
print("Masked tokens:", int(loss_mask.sum()))
