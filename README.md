# LLM from Scratch

A comprehensive implementation of a Large Language Model (LLM) built from scratch using PyTorch. This project covers all essential components including attention mechanisms, transformer blocks, tokenization, and training pipelines.

## Project Structure

```
llm-from-scratch-release/
├── model/                    # Core model architecture
│   ├── attention.py         # Multi-head attention mechanism
│   ├── block.py            # Transformer block
│   ├── gpt.py              # GPT-style model architecture
│   └── transformer.py      # Transformer utilities
│
├── data/                    # Data processing and preparation
│   ├── dataset.py          # Dataset handling
│   ├── download_data.py    # Data download utilities
│   ├── prepare_data.py     # Data preprocessing
│   ├── train_tokenizer.py  # Custom tokenizer training
│   └── instruct/           # Instruction-following dataset scripts
│
├── train.py                 # Main training script
├── generate.py              # Text generation script
├── chat.py                  # Interactive chat interface
├── eval.py                  # Evaluation utilities
├── count_params.py          # Parameter counting utilities
├── requirements.txt         # Python dependencies
└── test_*.py               # Test files for components
```

## Key Features

- **Attention Mechanisms**: Full implementation of multi-head self-attention
- **Transformer Architecture**: Complete transformer blocks with layer normalization
- **Training Pipeline**: Efficient training with support for pre-training and instruction tuning
- **Text Generation**: Sampling and greedy decoding strategies
- **Interactive Chat**: Chat interface for model interaction
- **Data Processing**: Tools for dataset preparation and tokenization

## Installation

1. Clone this repository:

```bash
git clone https://github.com/yourusername/llm-from-scratch.git
cd llm-from-scratch-release
```

2. Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py
```

### Generate Text

```bash
python generate.py --model-name gpt --prompt "Once upon a time"
```

### Interactive Chat

```bash
python chat.py
```

### Evaluate Model

```bash
python eval.py
```

## Testing

Run tests to verify component functionality:

```bash
python test_attention.py
python test_block.py
python test_gpt.py
python test_dataset.py
```

## Data Preparation

To prepare your own dataset:

```bash
python data/prepare_data.py
python data/train_tokenizer.py
```

For instruction-following datasets:

```bash
cd data/instruct
python prepare_instruct.py
```

## Model Architecture Details

### Attention Mechanism (`model/attention.py`)

- Multi-head self-attention
- Causal masking for autoregressive generation
- Scaled dot-product attention

### Transformer Block (`model/block.py`)

- Self-attention layer
- Feed-forward network
- Layer normalization
- Residual connections

### GPT Model (`model/gpt.py`)

- Token and positional embeddings
- Stack of transformer blocks
- Linear output layer for next token prediction

## Training Tips

1. Start with a smaller model for testing
2. Use appropriate learning rates (typically 1e-4 to 1e-3)
3. Monitor loss on validation set
4. Save checkpoints regularly
5. Consider using gradient accumulation for larger batches

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- tqdm (for progress bars)

## License

This project is open source and available under the MIT License.

## Authors

- Developed as an educational implementation of LLM training

## Acknowledgments

This implementation is inspired by:

- "Attention is All You Need" (Vaswani et al., 2017)
- OpenAI's GPT models
- Andrej Karpathy's educational resources

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues, questions, or suggestions, please open an issue on GitHub.
