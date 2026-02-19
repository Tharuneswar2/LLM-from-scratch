# Quick Start Guide

## Installation & Setup

### Step 1: Clone and Setup Environment

```bash
cd llm-from-scratch-release
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Verify Installation

Run the test files to ensure everything is set up correctly:

```bash
python test_attention.py
python test_block.py
python test_gpt.py
python test_dataset.py
python quick_test.py
```

### Step 3: Prepare Data (Optional)

To use your own dataset:

```bash
# Download and filter data
python data/download_data.py
python data/filter_english.py

# Prepare tokenizer and dataset
python data/train_tokenizer.py
python data/prepare_data.py
```

For instruction-following fine-tuning:

```bash
cd data/instruct
python prepare_instruct.py
```

## Common Tasks

### Train a Model

```bash
python train.py --epochs 10 --batch-size 32 --learning-rate 0.001
```

### Generate Text

```bash
python generate.py --model-checkpoint checkpoints/gpt_step_1000.pt \
                  --prompt "The future of AI" \
                  --max-tokens 100
```

### Chat with Model

```bash
python chat.py --model-checkpoint checkpoints/gpt_step_1000.pt
```

### Check Model Parameters

```bash
python count_params.py
```

## Project Architecture

### Core Components

1. **model/attention.py** - Multi-head self-attention mechanism
2. **model/block.py** - Transformer block with attention + FFN
3. **model/gpt.py** - Complete GPT-style model
4. **model/transformer.py** - Utility functions

### Training Pipeline

- **train.py** - Main training loop
- **data/prepare_data.py** - Data preprocessing
- **data/train_tokenizer.py** - Custom tokenizer training

### Inference & Evaluation

- **generate.py** - Text generation
- **chat.py** - Interactive chat interface
- **eval.py** - Model evaluation utilities

## Key Hyperparameters

Located in `train.py`:

- `vocab_size`: Vocabulary size
- `context_length`: Maximum sequence length
- `d_model`: Model dimension
- `num_heads`: Number of attention heads
- `num_layers`: Number of transformer blocks
- `learning_rate`: Training learning rate
- `batch_size`: Batch size
- `num_epochs`: Number of training epochs

## Tips for Success

1. **Start Small**: Test with a smaller model first (`d_model=256`, `num_layers=4`)
2. **Monitor Training**: Use validation loss to track progress
3. **Save Checkpoints**: Model saves periodically during training
4. **Adjust Learning Rate**: Start with 1e-4 and adjust based on loss curves
5. **Data Quality**: Clean, well-formatted data improves model quality

## Troubleshooting

**Out of Memory Error?**

- Reduce `batch_size` in train.py
- Reduce `context_length` for shorter sequences
- Use a smaller model (`d_model` and `num_layers`)

**Poor Generation Quality?**

- Train for more epochs
- Use more training data
- Adjust temperature in generate.py (lower = more focused)

**Slow Training?**

- Use GPU if available (PyTorch should detect automatically)
- Increase batch size if GPU memory allows
- Use gradient accumulation for effective larger batches

## Resources

- Original Transformer Paper: https://arxiv.org/abs/1706.03762
- GPT Paper Series: https://openai.com/research/
- Understanding Attention: https://jalammar.github.io/illustrated-transformer/

## Support

For issues or questions:

1. Check the README.md for detailed documentation
2. Review test files for usage examples
3. Open an issue on GitHub
