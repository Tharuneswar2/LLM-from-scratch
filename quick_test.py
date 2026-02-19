import sentencepiece as spm
sp = spm.SentencePieceProcessor()
sp.load("data/tokenizer/spm.model")

text = """### Instruction:
What is artificial intelligence?

### Response:
Artificial intelligence is the field of...
"""

print(sp.decode(sp.encode(text)))
