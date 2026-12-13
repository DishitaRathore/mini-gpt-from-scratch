import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class GPTConfig:
    vocab_size: int = 50_257
    context: int = 1_024
    layers: int = 12
    heads: int = 12
    width: int = 768

class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)

    def forward(self, x):
        batch, length, width = x.shape
        head_width = width // self.heads

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.reshape(batch, length, self.heads, head_width).transpose(1, 2)
        k = k.reshape(batch, length, self.heads, head_width).transpose(1, 2)
        v = v.reshape(batch, length, self.heads, head_width).transpose(1, 2)

        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return self.output(attended)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalAttention(config)

        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.width, config.width),
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(
            *(Block(config) for _ in range(config.layers))
        )
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.output.weight = self.tokens.weight

        residual_std = 0.02 / math.sqrt(2 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.output.weight, std=residual_std)
            nn.init.normal_(block.mlp[-1].weight, std=residual_std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids, targets=None):
        length = token_ids.size(1)
        if length > self.config.context:
            raise ValueError("Input is longer than the model's context window.")

        positions = torch.arange(length, device=token_ids.device)
        token_vectors = self.tokens(token_ids)
        position_vectors = self.positions(positions)
        x = token_vectors + position_vectors
        x = self.blocks(x)
        x = self.norm(x)
        if targets is None:
            return self.output(x[:, -1:]), None

        logits = self.output(x)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            targets.flatten(),
        )
        return logits, loss