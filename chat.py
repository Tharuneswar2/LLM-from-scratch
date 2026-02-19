import torch
import sentencepiece as spm
from model.gpt import GPT

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = "checkpoints/gpt_instruct_v1.pt"
SP_MODEL = "data/tokenizer/spm.model"

TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 40
REPETITION_PENALTY = 1.2
MAX_NEW_TOKENS = 150

# ---------------------------------------

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)

# Load model
model = GPT(
    vocab_size=32000,
    d_model=384,
    n_heads=6,
    n_layers=16
).to(DEVICE)

ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

eos_id = sp.eos_id()

def sample_next_token(logits, generated_ids):
    logits = logits / TEMPERATURE

    # repetition penalty
    for token_id in set(generated_ids):
        logits[token_id] /= REPETITION_PENALTY

    probs = torch.softmax(logits, dim=-1)

    # top-k
    if TOP_K > 0:
        topk_probs, topk_ids = torch.topk(probs, TOP_K)
        probs = torch.zeros_like(probs).scatter_(0, topk_ids, topk_probs)
        probs /= probs.sum()

    # top-p (nucleus)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    cutoff = cumulative > TOP_P
    cutoff[1:] = cutoff[:-1].clone()
    cutoff[0] = False
    probs[sorted_ids[cutoff]] = 0
    probs /= probs.sum()

    return torch.multinomial(probs, 1).item()

def generate(prompt):
    tokens = sp.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(DEVICE)
    generated = tokens.copy()

    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            logits = model(x)[0, -1]
            next_token = sample_next_token(logits, generated)

            generated.append(next_token)
            x = torch.cat(
                [x, torch.tensor([[next_token]], device=DEVICE)], dim=1
            )

            if next_token == eos_id:
                break

    return sp.decode(generated)

# ---------------- CHAT LOOP ----------------
print("\n🧠 Your GPT is ready! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"exit", "quit"}:
        break

    prompt = f"""### Instruction:
{user_input}

### Response:
"""

    output = generate(prompt)

    # clean echo
    if "### Response:" in output:
        output = output.split("### Response:")[-1]

    print("\nGPT:", output.strip(), "\n")


# import torch
# import sentencepiece as spm
# from model.gpt import GPT

# device = "cuda" if torch.cuda.is_available() else "cpu"

# # ---- load tokenizer ----
# sp = spm.SentencePieceProcessor()
# sp.load("data/tokenizer/spm.model")

# # ---- build model (MUST match training config) ----
# model = GPT(
#     vocab_size=32000,
#     d_model=384,
#     n_heads=6,
#     n_layers=16
# ).to(device)

# # ---- load checkpoint ----
# ckpt = torch.load("checkpoints/gpt_instruct_v1.pt", map_location=device)
# model.load_state_dict(ckpt["model"])

# model.eval()

# print("✅ Model loaded. Type 'exit' to quit.")

# # ---- chat loop ----
# while True:
#     user_input = input("\nYou: ")
#     if user_input.lower() == "exit":
#         break

#     prompt = f"User: {user_input}\nAssistant:"

#     tokens = sp.encode(prompt)
#     x = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

#     with torch.no_grad():
#         for _ in range(80):
#             logits = model(x)
#             logits = logits[:, -1, :] / 0.6  # temperature

#             probs = torch.softmax(logits, dim=-1)
#             next_token = torch.multinomial(probs, num_samples=1)

#             x = torch.cat([x, next_token], dim=1)

#             if next_token.item() == sp.eos_id():
#                 break

#     output = sp.decode(x[0].tolist())
#     response = output.split("Assistant:")[-1].strip()

#     print("\nAssistant:", response)
