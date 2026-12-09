"""Image-conditioned factors for the decoder's joint Q/K projection."""

import torch
from torch import nn


class SpatialProbe(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.heads = 4
        self.downsample = nn.Conv2d(dim, dim, 3, stride=2, padding=1, groups=dim, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.queries = nn.Parameter(torch.empty(1, 2 * rank, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.q = nn.Linear(dim, dim // 2)
        self.k = nn.Linear(dim, dim // 2)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.ones(()))

    def _heads(self, tokens):
        batch, length, _ = tokens.shape
        return tokens.reshape(batch, length, self.heads, -1).transpose(1, 2)

    def forward(self, features):
        context = self.proj(self.downsample(features)).flatten(2).transpose(1, 2)
        queries = self.queries.expand(context.shape[0], -1, -1)
        q = self._heads(self.q(queries))
        k = self._heads(self.k(context))
        v = self._heads(self.v(context))
        affinity = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        values = (affinity.softmax(-1) @ v).transpose(1, 2).reshape_as(queries)
        return queries + self.scale * self.out(values)


class CrossAttentionHyperAdapter(nn.Module):
    def __init__(self, dim, rank=8):
        super().__init__()
        self.probe = SpatialProbe(dim, rank)
        self.basis = nn.Linear(dim, dim)
        self.direction = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.direction.weight)
        nn.init.zeros_(self.direction.bias)
        self.rank = rank

    def forward(self, features, normalized):
        # Only the context branch stops gradients to the backbone.
        a_tokens, b_tokens = self.probe(features.detach()).chunk(2, dim=1)
        basis = self.basis(a_tokens)
        direction = self.direction(b_tokens)
        basis = basis / (torch.linalg.vector_norm(basis, dim=-1, keepdim=True) + 1e-6)
        direction = direction / (torch.linalg.vector_norm(direction, dim=-1, keepdim=True) + 1e-6)
        tokens = normalized.flatten(2).transpose(1, 2)
        coefficients = tokens @ basis.transpose(1, 2)
        delta = (coefficients @ direction) / self.rank
        return delta.transpose(1, 2).reshape(features.shape[0], -1, *features.shape[-2:])
