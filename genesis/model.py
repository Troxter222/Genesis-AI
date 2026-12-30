"""Decoder-only Transformer. Input [batch, time], output [batch, time, vocab]."""

import math

from torch import nn
from torch.nn import functional as F

from .attention import Attention, Rotary
from .embedding import TokenEmbedding


class SwiGLU(nn.Module):
    def __init__(self, width, ffn):
        super().__init__()
        self.up = nn.Linear(width, 2 * ffn, bias=False)
        self.down = nn.Linear(ffn, width, bias=False)

    def forward(self, x):
        gate, values = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * values)


class Block(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=1e-5)
        self.attention = Attention(width, heads)
        self.norm2 = nn.RMSNorm(width, eps=1e-5)
        self.ff = SwiGLU(width, ffn)

    def forward(self, x, rotate):
        x = x + self.attention(self.norm1(x), rotate)
        return x + self.ff(self.norm2(x))


class Genesis(nn.Module):
    def __init__(self, *, vocab_size, width, heads, layers, context, ffn):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("Each attention head needs an even number of channels.")
        self.context = context
        self.embedding = TokenEmbedding(vocab_size, width)
        self.rotate = Rotary(width // heads, context)
        self.blocks = nn.ModuleList(Block(width, heads, ffn) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for projection in (block.attention.out, block.ff.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, ids):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.context:
            raise ValueError("Expected a batch of nonempty sequences within context.")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x, self.rotate)
        return self.embedding.project(self.norm(x))
