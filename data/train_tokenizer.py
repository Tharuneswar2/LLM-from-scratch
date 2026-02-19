import sentencepiece as spm
import os

os.makedirs("data/tokenizer", exist_ok=True)

spm.SentencePieceTrainer.train(
    input="data/raw/wiki.txt",      # fast disk if possible
    model_prefix="data/tokenizer/spm",
    vocab_size=32000,
    model_type="bpe",

    input_sentence_size=3_000_000,      # sweet spot
    shuffle_input_sentence=True,
    num_threads=12,                     # 👈 matches nproc

    character_coverage=1.0,
    bos_id=1,
    eos_id=2,
    unk_id=0
)
print("Tokenizer trained and saved to data/tokenizer/spm.model")