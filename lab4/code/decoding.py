"""Batched beam search with separate finished hypotheses and Wu length scoring."""
import torch
from models.rnn import RNNSeq2Seq
from models.attention import AttentionLSTM
from models.custom_transformer import CustomTransformer


def block_trigrams(scores, ids):
    # ids excludes SOS. Only block continuations of the current two-token suffix.
    if ids.size(-1) >= 3:
        triples = ids.unfold(-1, 3, 1)
        row, pos = (triples[..., :2] == ids[:, None, -2:]).all(-1).nonzero(as_tuple=True)
        scores[row, triples[row, pos, 2]] = -torch.inf


def block_runs(scores, ids, word_mask):
    """Forbid a third consecutive alphabetic word, including its first trigram."""
    if ids.size(1) >= 2:
        last = ids[:, -1]
        rows = (last.eq(ids[:, -2]) & word_mask[last]).nonzero(as_tuple=True)[0]
        scores[rows, last[rows]] = -torch.inf


def reorder(state, index, attention):
    recurrent = state[0] if attention else state
    pair = tuple(t.index_select(1, index) for t in recurrent)
    if not attention:
        return pair
    return (pair, *(t.index_select(0, index) for t in state[1:]))


@torch.inference_mode()
def beam_decode(model, src, lengths, max_len=50, beam_size=1, alpha=0.,
                no_repeat_ngram_size=0, word_mask=None):
    if beam_size < 1 or max_len < 1 or alpha < 0 or no_repeat_ngram_size not in (0, 3):
        raise ValueError('Invalid beam, length or repetition setting')
    batch, width = len(src), beam_size
    recurrent = isinstance(model, RNNSeq2Seq)
    attention = isinstance(model, AttentionLSTM)
    custom = isinstance(model, CustomTransformer)
    if recurrent:
        state = model.encode(src, lengths)
    elif custom:
        memory, mask = model.encode(src)
        cache = [{} for _ in model.decoder]
    else:
        mask = src.eq(0)
        memory = model.transformer.encoder(model.embed(src, model.src_embedding),
                                            src_key_padding_mask=mask)
    ids = src.new_ones(batch, 1)
    score = torch.zeros(batch, 1, device=src.device)
    best = torch.full_like(score[:, 0], -torch.inf)
    completed = src.new_zeros(batch, max_len)
    rows = torch.arange(batch, device=src.device)
    for step in range(1, max_len + 1):
        if recurrent:
            out, state = model.step(ids[:, -1:], state)
            logits = out[:, 0]
        elif custom:
            logits, _ = model.decode(ids, memory, mask, cache, last=True)
        else:
            logits = model.decode(ids, memory, mask, last_only=True)
        logp = logits.log_softmax(-1)
        logp[:, :2] = -torch.inf
        if no_repeat_ngram_size:
            block_trigrams(logp, ids[:, 1:])
        if word_mask is not None:
            block_runs(logp, ids[:, 1:], word_mask)
        vocab = logp.size(-1)
        candidates = logp.view(batch, -1, vocab) + score.unsqueeze(-1)
        flat = candidates.flatten(1)
        if width == 1:
            values, indices = flat.max(1, keepdim=True)
        else:
            values, indices = flat.topk(2 * width, 1)
        # Only EOS hypotheses in the top B qualify. Never expand finished paths.
        finish = values[:, :width].masked_fill(indices[:, :width] % vocab != 2, -torch.inf)
        eos, slot = finish.max(1)
        penalty = ((5 + step) / 6) ** alpha
        improve = eos / penalty > best
        source = indices[rows, slot] // vocab + rows * score.size(1)
        completed[improve] = 0
        completed[improve, :step-1] = ids[source[improve], 1:]
        completed[improve, step-1] = 2
        best = torch.maximum(best, eos / penalty)
        live = values.masked_fill(indices % vocab == 2, -torch.inf)
        new_score, slots = live.topk(width, 1)
        chosen = indices.gather(1, slots)
        parent = (chosen // vocab + rows[:, None] * score.size(1)).flatten()
        ids = torch.cat((ids[parent], (chosen % vocab).reshape(-1, 1)), 1)
        score = new_score
        # Future log probabilities cannot increase the cumulative sum.
        # Even with the largest possible length penalty, no live path can win.
        if (score[:, 0] / (((5 + max_len) / 6) ** alpha) <= best).all():
            break
        if recurrent:
            state = reorder(state, parent, attention)
        else:
            memory, mask = memory[parent], mask[parent]
            if custom:
                for layer in cache:
                    for k, pair in layer.items():
                        layer[k] = tuple(t[parent] for t in pair)
    active = score[:, 0] / penalty > best
    completed[active, :step] = ids[::width][active, 1:]
    return completed[:, :int(completed.ne(0).sum(1).max())]


def align(model, src, lengths, ids):
    prefix = torch.cat((torch.ones_like(ids[:, :1]), ids[:, :-1]), 1)
    _, maps = model(src, lengths, prefix, return_attn=True)
    weights = maps[-1].mean(1) if isinstance(maps, list) else maps
    return weights.masked_fill((src <= 2)[:, None], -torch.inf).argmax(-1)
