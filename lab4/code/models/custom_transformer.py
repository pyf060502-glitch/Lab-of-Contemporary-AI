"""Vaswani et al. 2017, Xiong et al. 2020; optional RMSNorm, RoPE and SwiGLU."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def angles(x, offset):
    dim = x.size(-1)
    pos = torch.arange(offset, offset + x.size(-2), device=x.device)
    rate = torch.arange(0, dim, 2, device=x.device) / dim
    return (pos[:, None] * 10000. ** (-rate)).to(x.dtype)


def rotate(x, offset):
    theta = angles(x, offset)
    c, s = theta.cos(), theta.sin()
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)


class CustomMultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout, rotary):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError('Expected an even number of features per head')
        self.heads, self.rotary = heads, rotary
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]
        self.drop = nn.Dropout(dropout)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x, context, mask, offset=0, cache=None, cross=False):
        q = self.split(self.q(x))
        if self.rotary:
            q = rotate(q, offset)
        name = 'memory' if cross else 'prefix'
        old = None if cache is None else cache.get(name)
        if cross and old is not None:
            k, v = old
        else:
            k, v = self.split(self.k(context)), self.split(self.v(context))
            if self.rotary:
                k = rotate(k, 0 if cross else offset)
            if old is not None:
                k, v = torch.cat((old[0], k), 2), torch.cat((old[1], v), 2)
            if cache is not None:
                cache[name] = k, v
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        prob = logits.masked_fill(mask, -torch.inf).softmax(-1)
        merged = (self.drop(prob) @ v).transpose(1, 2).flatten(2)
        return self.out(merged), prob


class Block(nn.Module):
    def __init__(self, dim, heads, ff, dropout, variant, decoder):
        super().__init__()
        self.pre = variant != 'classic'
        self.modern = variant == 'modern'
        norm = RMSNorm if variant in ('rms','rope','modern') else nn.LayerNorm
        rotary = variant in ('rope','modern')
        self.norms = nn.ModuleList(norm(dim) for _ in range(3 if decoder else 2))
        self.self_attn = CustomMultiHeadAttention(dim, heads, dropout, rotary)
        if decoder:
            self.cross_attn = CustomMultiHeadAttention(dim, heads, dropout, rotary)
        self.up = nn.Linear(dim, ff, bias=not self.modern)
        self.down = nn.Linear(ff, dim, bias=not self.modern)
        if self.modern:
            self.gate = nn.Linear(dim, ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, memory=None, source_mask=None, offset=0, cache=None):
        def residual(x, delta, norm):
            out = x + self.drop(delta)
            return out if self.pre else norm(out)

        norm = self.norms[0]
        z = norm(x) if self.pre else x
        delta, _ = self.self_attn(z, z, mask, offset, cache)
        x = residual(x, delta, norm)
        weights = None
        if memory is not None:
            norm = self.norms[1]
            z = norm(x) if self.pre else x
            delta, weights = self.cross_attn(z, memory, source_mask, offset, cache, True)
            x = residual(x, delta, norm)
        norm = self.norms[-1]
        z = norm(x) if self.pre else x
        ff = F.silu(self.gate(z)) * self.up(z) if self.modern else F.relu(self.up(z))
        return residual(x, self.down(self.drop(ff)), norm), weights


class CustomTransformer(nn.Module):
    def __init__(self, src_size, tgt_size, variant, dim, heads, layers, ff, dropout):
        super().__init__()
        if variant not in ('classic', 'preln', 'rms', 'rope', 'modern'):
            raise ValueError(variant)
        self.rotary = variant in ('rope','modern')
        self.src_embedding = nn.Embedding(src_size, dim, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_size, dim, padding_idx=0)
        self.output = nn.Linear(dim, tgt_size)
        self.output.weight = self.tgt_embedding.weight
        self.drop = nn.Dropout(dropout)
        args = dim, heads, ff, dropout, variant
        self.encoder = nn.ModuleList(Block(*args, False) for _ in range(layers))
        self.decoder = nn.ModuleList(Block(*args, True) for _ in range(layers))
        norm = RMSNorm if variant in ('rms','rope','modern') else nn.LayerNorm
        self.encoder_norm, self.decoder_norm = norm(dim), norm(dim)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_embedding.weight[0].zero_()
            self.tgt_embedding.weight[0].zero_()

    def embed(self, ids, embedding, offset=0):
        x = embedding(ids) * math.sqrt(embedding.embedding_dim)
        if not self.rotary:
            phase = angles(x, offset)
            x = x + torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)
        return self.drop(x)

    def encode(self, src):
        mask = src[:, None, None, :].eq(0)
        x = self.embed(src, self.src_embedding)
        for block in self.encoder:
            x, _ = block(x, mask)
        return self.encoder_norm(x), mask

    def decode(self, ids, memory, source_mask, cache=None, last=False, collect=False):
        # Cache is local to one batch. Padding keys are masked even for finished rows.
        size = ids.size(1)
        offset = size - 1 if cache is not None else 0
        x = self.embed(ids[:, offset:], self.tgt_embedding, offset)
        mask = ids[:, None, None, :].eq(0)
        if cache is None:
            mask = mask | torch.ones(size, size, device=x.device, dtype=torch.bool).triu(1)
        maps = []
        for i, block in enumerate(self.decoder):
            x, prob = block(x, mask, memory, source_mask, offset,
                            None if cache is None else cache[i])
            if collect:
                maps.append(prob)
        x = self.decoder_norm(x)
        return self.output(x[:, -1] if last else x), maps

    def forward(self, src, lengths, tgt_in, teacher_forcing=1., return_attn=False):
        scores, maps = self.decode(tgt_in, *self.encode(src), collect=return_attn)
        return (scores, maps) if return_attn else scores

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len=50, use_kv_cache=True,
                      return_attn=False, fixed_steps=False):
        memory = self.encode(src)
        ids = src.new_ones((len(src), 1))
        done = src.new_zeros(len(src), dtype=torch.bool)
        cache = [{} for _ in self.decoder] if use_kv_cache else None
        maps = []
        for _ in range(max_len):
            scores, weights = self.decode(ids, *memory, cache, last=True, collect=return_attn)
            if return_attn:
                maps.append(weights[-1][:, :, -1].mean(1))
            token = (scores[:, 2:].argmax(-1) + 2).masked_fill(done, 0)
            ids = torch.cat((ids, token[:, None]), 1)
            done |= token.eq(2)
            if not fixed_steps and done.all():
                break
        return (ids[:, 1:], torch.stack(maps, 1)) if return_attn else ids[:, 1:]
