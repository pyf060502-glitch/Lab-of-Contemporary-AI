"""Fixed-context, unidirectional LSTM encoder-decoder without attention."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNSeq2Seq(nn.Module):
    def __init__(self, src_size, tgt_size, dim=256, hidden=360, layers=2, dropout=.3):
        super().__init__()
        self.src_embedding = nn.Embedding(src_size, dim, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_size, dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.LSTM(dim, hidden, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0)
        self.decoder = nn.LSTM(dim, hidden, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0)
        self.projection = nn.Linear(hidden, dim)
        self.output = nn.Linear(dim, tgt_size)
        self.output.weight = self.tgt_embedding.weight

    def encode(self, src, lengths):
        packed = pack_padded_sequence(self.dropout(self.src_embedding(src)),
            lengths.cpu(), batch_first=True, enforce_sorted=False)
        return self.encoder(packed)[1]

    def step(self, token, state):
        out, state = self.decoder(self.dropout(self.tgt_embedding(token)), state)
        return self.output(self.dropout(self.projection(out))), state

    def forward(self, src, lengths, tgt_in, teacher_forcing=1.0):
        state = self.encode(src, lengths)
        if teacher_forcing == 1.0:
            return self.step(tgt_in, state)[0]
        token = tgt_in[:, :1]
        logits = []
        for t in range(tgt_in.size(1)):
            out, state = self.step(token, state)
            logits.append(out)
            if t + 1 < tgt_in.size(1):
                use_truth = torch.rand((src.size(0), 1), device=src.device) < teacher_forcing
                # Apply the same PAD/SOS exclusion as greedy decoding.
                predicted = out[..., 2:].argmax(-1) + 2
                token = torch.where(use_truth, tgt_in[:, t+1:t+2], predicted)
        return torch.cat(logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len=50):
        state = self.encode(src, lengths)
        token = torch.full((src.size(0), 1), 1, device=src.device, dtype=torch.long)
        done = torch.zeros(src.size(0), device=src.device, dtype=torch.bool)
        results = []
        for _ in range(max_len):
            logits, state = self.step(token, state)
            logits[..., :2] = -torch.inf
            token = logits.argmax(-1)
            token[done] = 0
            results.append(token)
            done |= token.squeeze(1).eq(2)
            if done.all():
                break
        return torch.cat(results, dim=1)
