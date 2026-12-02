# MiniGPT: Decoder-Only Transformer from Scratch

A PyTorch implementation of a small decoder-only Transformer language model,
implemented from scratch based on the Transformer architecture described in
"Attention Is All You Need".

## Dataset

Tiny Shakespeare

## Architecture

- Token embeddings
- Positional embeddings
- Causal self-attention
- Multi-head attention
- Scaled dot-product attention
- Feed-forward networks
- Layer normalization
- Residual connections
- AdamW optimization
- Autoregressive text generation

## Training Results

The model was trained for 5,000 iterations on the Tiny Shakespeare
dataset using Apple Silicon MPS acceleration.

![Training and validation loss](results/loss_curve.png)

## Model Capacity Experiment

To investigate the impact of Transformer model capacity on language modelling performance, two decoder-only Transformer configurations were trained on the Tiny Shakespeare dataset for 5,000 iterations using PyTorch and Apple Metal Performance Shaders (MPS).

### Experimental Configuration

| Hyperparameter | Small Model | Base Model |
|---|---:|---:|
| Embedding Dimension | 32 | 64 |
| Attention Heads | 2 | 4 |
| Transformer Layers | 2 | 4 |
| Context Length | 32 | 32 |
| Batch Size | 16 | 16 |
| Learning Rate | 0.001 | 0.001 |
| Dropout | 0.0 | 0.0 |
| Training Iterations | 5,000 | 5,000 |
| Trainable Parameters | 30,529 | 209,729 |
| Final Training Loss | ~1.95 | ~1.67 |
| Final Validation Loss | ~2.03 | ~1.82 |

*Loss values are approximate readings from the recorded loss curves.*

### Base Model Training Curve

![Base Model Loss Curve](results/loss_curve_base.png)

### Small Model Training Curve

![Small Model Loss Curve](results/loss_curve_small.png)

### Experimental Findings

- Both models demonstrated consistent reductions in training and validation loss.
- The base model achieved approximately 10.3% lower final validation loss than the small model.
- Increasing embedding dimensions, attention heads and Transformer layers improved predictive performance.
- The small model used approximately 85.4% fewer trainable parameters.
- Both models demonstrated continued validation loss reduction, with no clear evidence of significant overfitting during training.
- The experiment highlights the trade-off between model capacity, parameter efficiency and predictive performance.

### Generated Text Samples

- [Base Model Generated Text](results/sample_base.txt)
- [Small Model Generated Text](results/sample_small.txt)

The base model checkpoint is retained for local inference. The small model's loss curve and generated text are retained for experimental comparison.

## Installation

```bash
git clone https://github.com/DishitaRathore/mini-gpt-from-scratch.git
cd mini-gpt-from-scratch
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

The model automatically selects CUDA, Apple MPS or CPU
depending on hardware availability.

## Text Generation

After training, run:

```bash
python generate.py
```

Generate text using a custom prompt:

```bash
python generate.py --prompt "ROMEO:" --max_new_tokens 500
```

Specify a trained checkpoint:

```bash
python generate.py --checkpoint mini_gpt_base.pt --max_new_tokens 500
```

Model checkpoints are excluded from the repository.
Training is required before inference.

## Limitations

- Small character-level vocabulary.
- Limited context length of 32 characters.
- Generated text may contain grammatical errors and invented words.
- Trained exclusively on the Tiny Shakespeare dataset.

## Acknowledgements

Inspired by Andrej Karpathy's "Let's build GPT:
from scratch, in code, spelled out" tutorial.