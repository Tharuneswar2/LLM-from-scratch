import json
import sentencepiece as spm
import numpy as np

sp = spm.SentencePieceProcessor()
sp.load("data/tokenizer/spm.model")

with open("data/instruct/alpaca_data.json") as f:
    data = json.load(f)

all_tokens = []
style = "Clear, simple, beginner-friendly explanation."

for item in data:
    prompt = f"""### Instruction:
        {item['instruction']}
        ### Style:
        {style}
        ### Response:
        {item['output']}
        """
    tokens = sp.encode(prompt)
    all_tokens.extend(tokens)

np.save("data/instruct/tokens_alpaca.npy", np.array(all_tokens, dtype=np.int32))

print("Saved tokens:", len(all_tokens))
