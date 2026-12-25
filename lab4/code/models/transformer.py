"""PyTorch Transformer with boolean causal/padding masks and sinusoidal positions."""
import math
import torch
from torch import nn


class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_size, tgt_size, dim=256, heads=8, layers=3, ff=512, dropout=.1):
        super().__init__()
        self.dim = dim
        self.src_embedding = nn.Embedding(src_size, dim, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_size, dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Transformer(dim, heads, layers, layers, ff, dropout,
                                           activation='relu', batch_first=True)
        self.output = nn.Linear(dim, tgt_size)
        self.output.weight = self.tgt_embedding.weight
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_embedding.weight[0].zero_()
            self.tgt_embedding.weight[0].zero_()

    def embed(self, tokens, embedding):
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(1)
        rates = torch.exp(torch.arange(0, self.dim, 2, device=tokens.device)
                          * (-math.log(10000.0) / self.dim))
        angles = positions * rates
        pe = embedding.weight.new_zeros(tokens.size(1), self.dim)
        pe[:, 0::2], pe[:, 1::2] = angles.sin(), angles[:, :self.dim//2].cos()
        return self.dropout(embedding(tokens) * math.sqrt(self.dim) + pe)

    def decode(self, tgt, memory, src_mask, *, last_only=False):
        mask = torch.ones(tgt.size(1), tgt.size(1), dtype=torch.bool,
                          device=tgt.device).triu(1)
        out = self.transformer.decoder(self.embed(tgt, self.tgt_embedding), memory,
            tgt_mask=mask, tgt_key_padding_mask=tgt.eq(0), memory_key_padding_mask=src_mask)
        # Greedy decoding needs vocabulary scores only for the newest position.
        return self.output(out[:, -1] if last_only else out)

    def forward(self, src, lengths, tgt_in, teacher_forcing=1.0):
        memory = self.transformer.encoder(self.embed(src, self.src_embedding),
                                           src_key_padding_mask=src.eq(0))
        return self.decode(tgt_in, memory, src.eq(0))

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len=50):
        mask = src.eq(0)
        memory = self.transformer.encoder(self.embed(src, self.src_embedding),
                                           src_key_padding_mask=mask)
        tokens = torch.ones(src.size(0), 1, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(tokens, memory, mask, last_only=True)
            logits[:, :2] = -torch.inf
            token = logits.argmax(-1)
            token[done] = 0
            tokens = torch.cat([tokens, token[:, None]], dim=1)
            done |= token.eq(2)
            if done.all():
                break
        return tokens[:, 1:]
