# MiniGPT — Decoder-Only Transformer from Scratch

A character-level, autoregressive language model implemented
from scratch in PyTorch, inspired by the Transformer architecture
introduced in the paper "Attention Is All You Need" and Andrej
Karpathy's GPT implementation tutorial.

The project explores the internal architecture, training process,
text generation capabilities, and model capacity trade-offs of
GPT-style language models.

## Overview

MiniGPT implements a decoder-only Transformer without relying
on pretrained language models or high-level Transformer libraries.

The model is trained on the Tiny Shakespeare dataset using
Apple Silicon GPU acceleration through PyTorch's Metal Performance
Shaders (MPS) backend.

Two model configurations are evaluated to investigate the
relationship between model capacity, parameter efficiency,
and language modelling performance.

## Key Features

- Character-level tokenization and vocabulary construction
- Learnable token and positional embeddings
- Scaled dot-product attention
- Causal multi-head self-attention
- Feed-forward neural networks
- Residual connections and layer normalization
- Autoregressive next-token prediction
- Cross-entropy loss and AdamW optimization
- CUDA, Apple MPS, and CPU support
- Model checkpoint saving and loading
- Training and validation loss visualization
- Model capacity experimentation
- Custom prompt-based text generation

## Model Architecture

The model consists of stacked decoder-only Transformer blocks
that learn contextual representations through causal self-attention.

```mermaid
flowchart TD
    A[Input Token IDs] --> B[Token Embeddings]
    A --> C[Positional Embeddings]
    B --> D[Combined Embeddings]
    C --> D
    D --> E[Transformer Blocks]
    E --> F[Final Layer Normalization]
    F --> G[Linear Language Model Head]
    G --> H[Logits]
    H --> I[Softmax]
    I --> J[Next Token Sampling]
    J --> K[Autoregressive Text Generation]
```

Each Transformer block contains:

1. Layer normalization
2. Causal multi-head self-attention
3. Residual connection
4. Layer normalization
5. Feed-forward neural network
6. Residual connection

Scaled dot-product attention is implemented as:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$

Where:

- $Q$ represents Query vectors.
- $K$ represents Key vectors.
- $V$ represents Value vectors.
- $d_k$ represents the attention head dimension.
- $M$ represents the causal attention mask.

The causal mask prevents tokens from attending to future
positions during training and generation.

## Dataset

The model is trained on the Tiny Shakespeare dataset,
a collection of Shakespeare's literary works.

- Tokenization: Character-level
- Vocabulary size: 65 unique characters
- Training split: 90%
- Validation split: 10%
- Training objective: Next-character prediction

Dataset source:

[Karpathy's Tiny Shakespeare Dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

## Training Configuration

| Hyperparameter | Base Model |
|---|---:|
| Embedding Dimension | 64 |
| Attention Heads | 4 |
| Transformer Layers | 4 |
| Attention Head Size | 16 |
| Context Length | 32 |
| Batch Size | 16 |
| Learning Rate | 0.001 |
| Dropout | 0.0 |
| Training Iterations | 5,000 |
| Optimizer | AdamW |
| Loss Function | Cross-Entropy |
| Random Seed | 1337 |
| Trainable Parameters | 209,729 |

Training was performed locally on an Apple Silicon MacBook
using PyTorch MPS GPU acceleration.

## Model Capacity Experiment

Two Transformer configurations were trained on the same dataset
for 5,000 iterations to investigate the effect of overall model
capacity on language modelling performance.

### Experimental Results

| Metric | Small Model | Base Model |
|---|---:|---:|
| Embedding Dimension | 32 | 64 |
| Attention Heads | 2 | 4 |
| Transformer Layers | 2 | 4 |
| Context Length | 32 | 32 |
| Training Iterations | 5,000 | 5,000 |
| Trainable Parameters | 30,529 | 209,729 |
| Final Training Loss | ~1.95 | ~1.67 |
| Final Validation Loss | ~2.03 | ~1.82 |

*Loss values are approximate readings from the recorded loss
curves. The small-model parameter count is calculated from
its architecture.*

### Base Model Loss Curve

![Base Model Training and Validation Loss](results/loss_curve_base.png)

### Small Model Loss Curve

![Small Model Training and Validation Loss](results/loss_curve_small.png)

### Experimental Findings

- Both models demonstrated substantial reductions in training
  and validation loss.

- The base model achieved approximately 10% lower final
  validation loss compared with the small model.

- Increasing overall model capacity improved predictive
  performance in the tested configurations.

- The small model used approximately 85% fewer trainable
  parameters, demonstrating greater parameter efficiency.

- Validation loss continued to decrease throughout the observed
  training period, with no clear evidence of significant
  overfitting.

- Since multiple architectural hyperparameters were changed
  together, the experiment measures the combined effect of
  model capacity rather than the isolated contribution of
  individual hyperparameters.

## Generated Text Samples

The trained model learns patterns in Shakespeare's writing,
including character names, dialogue formatting, punctuation,
and stylistic vocabulary.

Generated samples from both configurations are available below:

- [Base Model Generated Text](results/sample_base.txt)
- [Small Model Generated Text](results/sample_small.txt)

The base model checkpoint is retained for local inference.
The small model's loss curve and generated sample are retained
for experimental comparison.

## Project Structure

```text
mini-gpt-from-scratch/
├── model.py
├── train.py
├── generate.py
├── input.txt
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── loss_curve_base.png
    ├── loss_curve_small.png
    ├── sample_base.txt
    └── sample_small.txt
```

| File | Description |
|---|---|
| `model.py` | Decoder-only Transformer architecture |
| `train.py` | Dataset preparation, training, evaluation and checkpoint saving |
| `generate.py` | Checkpoint loading and autoregressive text generation |
| `input.txt` | Tiny Shakespeare training corpus |
| `requirements.txt` | Project dependencies |
| `results/` | Experimental loss curves and generated text samples |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/DishitaRathore/mini-gpt-from-scratch.git
cd mini-gpt-from-scratch
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Training

Train the base model from randomly initialized weights:

```bash
python train.py
```

The training script automatically selects the available device:

- CUDA for compatible NVIDIA GPUs
- MPS for compatible Apple Silicon GPUs
- CPU when GPU acceleration is unavailable

After training, the following files are generated:

```text
mini_gpt_base.pt
loss_curve.png
```

Model checkpoints are excluded from Git version control.

## Text Generation

Once a trained checkpoint is available, generate text without
retraining the model.

### Default generation

```bash
python generate.py
```

### Custom prompt

```bash
python generate.py --prompt "ROMEO:" --max_new_tokens 500
```

### Specify a checkpoint

```bash
python generate.py --checkpoint mini_gpt_base.pt --max_new_tokens 500
```

### Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--checkpoint` | Path to a compatible trained checkpoint | `mini_gpt_base.pt` |
| `--prompt` | Initial text for generation | Empty |
| `--max_new_tokens` | Number of new characters to generate | 2000 |

The checkpoint architecture must match the configuration
defined in `model.py`.

Prompts must contain characters present in the training vocabulary.

## Technologies Used

- Python
- PyTorch
- Matplotlib
- Apple Metal Performance Shaders (MPS)
- Git and GitHub

## Limitations

- Limited context length of 32 characters.
- Character-level tokenization instead of subword tokenization.
- Small training corpus and model capacity.
- Generated text may contain grammatical errors and invented words.
- The model is designed for text continuation rather than
  instruction following or conversational assistance.

## Future Improvements

- Byte Pair Encoding (BPE) tokenization
- Larger context windows and training datasets
- Configurable model architecture and hyperparameters
- Checkpoints containing model configuration and vocabulary
- Temperature and top-k sampling
- More extensive hyperparameter experimentation
- Interactive text generation interface

## References and Acknowledgements

- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)

- [Let's Build GPT from Scratch — Andrej Karpathy](https://www.youtube.com/watch?v=kCc8FmEb1nY)

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

- [Tiny Shakespeare Dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

This project was developed as an educational implementation
to understand the fundamental architecture, optimization,
training dynamics, and inference mechanisms of GPT-style
language models.