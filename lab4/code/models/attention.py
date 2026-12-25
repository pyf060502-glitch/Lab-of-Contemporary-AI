"""Luong et al. (2015) fusion with general or Bahdanau et al. (2015) scoring."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .rnn import RNNSeq2Seq


class AttentionLSTM(RNNSeq2Seq):
    def __init__(self, src_size, tgt_size, dim, hidden, layers, dropout,
                 attn_type, attention_dim=None):
        super().__init__(src_size, tgt_size, dim, hidden, layers, dropout)
        self.additive = attn_type == 'bahdanau'
        self.fixed = attn_type == 'fixed'
        if attn_type not in ('luong', 'bahdanau', 'fixed'):
            raise ValueError(attn_type)
        width = (attention_dim or hidden) if self.additive else hidden
        self.decoder_key = nn.Identity() if self.fixed else nn.Linear(hidden, width, bias=False)
        if self.additive:
            self.decoder_query = nn.Linear(hidden, width, bias=False)
            self.decoder_energy = nn.Linear(width, 1, bias=False)
        self.projection = nn.Linear(2 * hidden, dim)

    def encode(self, src, lengths):
        packed = pack_padded_sequence(self.dropout(self.src_embedding(src)),
                                      lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, state = self.encoder(packed)
        memory, _ = pad_packed_sequence(outputs, batch_first=True, total_length=src.size(1))
        return state, memory, self.decoder_key(memory), src.eq(0)

    def attend(self, token, bundle):
        state, memory, keys, mask = bundle
        query, state = self.decoder(self.dropout(self.tgt_embedding(token)), state)
        if self.fixed:
            # Fixed context at the last non-padding encoder position (EOS).
            end = (~mask).sum(1, keepdim=True) - 1
            scores = torch.zeros_like(mask, dtype=query.dtype).fill_(-torch.inf)
            scores = scores.scatter(1, end, 0.).unsqueeze(1)
        elif self.additive:
            energy = torch.tanh(self.decoder_query(query) + keys)
            scores = self.decoder_energy(energy).transpose(1, 2)
        else:
            scores = query @ keys.transpose(1, 2)
        weights = scores.masked_fill(mask[:, None], -torch.inf).softmax(-1)
        fused = torch.cat((query, weights @ memory), dim=-1)
        logits = self.output(self.dropout(self.projection(fused).tanh()))
        return logits, (state, memory, keys, mask), weights

    def step(self, token, state):
        return self.attend(token, state)[:2]

    def forward(self, src, lengths, tgt_in, teacher_forcing=1., return_attn=False):
        state = self.encode(src, lengths)
        token = tgt_in[:, :1]
        outputs, alignments = [], []
        for i in range(tgt_in.size(1)):
            logits, state, weights = self.attend(token, state)
            outputs.append(logits)
            if return_attn:
                alignments.append(weights)
            if i + 1 < tgt_in.size(1):
                token = tgt_in[:, i+1:i+2]
                if teacher_forcing < 1:
                    gold = torch.rand(token.shape, device=src.device) < teacher_forcing
                    token = torch.where(gold, token, logits[..., 2:].argmax(-1) + 2)
        scores = torch.cat(outputs, 1)
        return (scores, torch.cat(alignments, 1)) if return_attn else scores

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len=50, return_attn=False):
        ids = super().greedy_decode(src, lengths, max_len)
        if not return_attn:
            return ids
        prefix = torch.cat((torch.ones_like(ids[:, :1]), ids[:, :-1]), 1)
        return ids, self(src, lengths, prefix, return_attn=True)[1]
