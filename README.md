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