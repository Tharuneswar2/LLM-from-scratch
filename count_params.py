from model.gpt import GPT

# model = GPT(
#     vocab_size=32000,
#     n_layers=16,
#     d_model=512,
#     n_heads=8
# )
model = GPT(
    vocab_size=32000,
    n_layers=16,
    d_model=384,
    n_heads=6
)

total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total / 1e6:.2f}M")
