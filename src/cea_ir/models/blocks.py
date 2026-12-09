"""Channel attention, gated feed-forward layers and multi-resolution sampling."""

import torch
from torch import nn
from torch.nn import functional as F

from .adapter import CrossAttentionHyperAdapter


class ChannelNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        tokens = x.permute(0, 2, 3, 1)
        mean = tokens.mean(-1, keepdim=True)
        variance = tokens.var(-1, unbiased=False, keepdim=True)
        tokens = (tokens - mean) / torch.sqrt(variance + 1e-5)
        return (tokens * self.weight + self.bias).permute(0, 3, 1, 2)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x, qk_delta=None):
        batch, dim, height, width = x.shape
        qkv = self.qkv(x)
        if qk_delta is not None:
            qk, value = qkv.split((2 * dim, dim), dim=1)
            qkv = torch.cat((qk + qk_delta, value), dim=1)
        q, k, v = self.qkv_dwconv(qkv).reshape(batch, 3, self.heads, -1, height * width).unbind(1)
        attention = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
        values = (attention * self.temperature).softmax(-1) @ v
        return self.project_out(values.reshape_as(x))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = 2 * dim
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        first, second = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(first) * second)


class Block(nn.Module):
    def __init__(self, dim, heads, adapted):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.norm2 = ChannelNorm(dim)
        self.attn = Attention(dim, heads)
        self.ffn = FeedForward(dim)
        self.adapter = CrossAttentionHyperAdapter(dim) if adapted else None

    def forward(self, x):
        normalized = self.norm1(x)
        delta = self.adapter(x, normalized) if self.adapter is not None else None
        x = x + self.attn(normalized, delta)
        return x + self.ffn(self.norm2(x))


def stage(dim, heads, depth, decoder=False):
    return nn.Sequential(*(Block(dim, heads, decoder and i % 2 == 0) for i in range(depth)))


def downsample(dim):
    return nn.Sequential(nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2))


def upsample(dim):
    return nn.Sequential(nn.Conv2d(dim, dim * 2, 3, padding=1, bias=False), nn.PixelShuffle(2))
