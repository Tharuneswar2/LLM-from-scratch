
import torch
import sentencepiece as spm
from model.gpt import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"

sp = spm.SentencePieceProcessor()
sp.load("data/tokenizer/spm.model")

model = GPT(
    vocab_size=32000,
    d_model=384,
    n_heads=6,
    n_layers=16
).to(device)

ckpt = torch.load("checkpoints/gpt_instruct_v1.pt", map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()


bad_phrases = [
    "### Instruction",
    "### Response",
    "<|endofinstruction|>",
]

bad_ids = []
for p in bad_phrases:
    bad_ids.extend(sp.encode(p))
bad_ids = list(set(bad_ids))

# Explain neural networks like I am 10 years old to understand the words.


prompt = """### Instruction:
Define what a dog is in one sentence.

### Response:
"""

x = torch.tensor(sp.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)

# max_new_tokens = 150
# temperature = 0.6
# top_k = 20
# top_p = 0.9

# temperature = 0.85
# top_p = 0.95
# top_k = 50
# max_new_tokens = 120
# repetition_penalty = 1.25

temperature = 0.6
top_p = 0.9
top_k = 30
repetition_penalty = 1.2
max_new_tokens = 80


# with torch.no_grad():
#     for _ in range(max_new_tokens):
#         logits = model(x)
#         logits = logits[:, -1, :] / temperature

#         logits[:, bad_ids] = -1e9

#         values, indices = torch.topk(logits, top_k)
#         probs = torch.softmax(values, dim=-1)
#         next_token = indices.gather(-1, torch.multinomial(probs, 1))

#         x = torch.cat([x, next_token], dim=1)

#         stop_id = sp.eos_id()
#         bad_ids = sp.encode("### Instruction")

#         if next_token.item() == stop_id:
#             break

with torch.no_grad():
    for _ in range(max_new_tokens):
        logits = model(x)
        logits = logits[:, -1, :] / temperature

        # Apply repetition penalty to tokens already in the sequence
        for token_id in set(x[0].tolist()):
            logits[0, token_id] /= repetition_penalty

        logits[:, bad_ids] = -1e9

        values, indices = torch.topk(logits, top_k)
        probs = torch.softmax(values, dim=-1)
        next_token = indices.gather(-1, torch.multinomial(probs, 1))

        x = torch.cat([x, next_token], dim=1)

        stop_id = sp.eos_id()
        bad_ids = sp.encode("### Instruction")

        if next_token.item() == stop_id:
            break

decoded = sp.decode(x[0].tolist())
print("\n=== MODEL RESPONSE ===\n")
print(decoded)
