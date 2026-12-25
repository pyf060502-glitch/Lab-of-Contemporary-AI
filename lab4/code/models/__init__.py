"""Model factory and parameter accounting, counting tied tensors only once."""
from .rnn import RNNSeq2Seq
from .transformer import TransformerSeq2Seq


def build_model(cfg, vocab):
    options = dict(cfg['model'])
    kind = options.pop('type')
    classes = {'rnn': RNNSeq2Seq, 'transformer': TransformerSeq2Seq}
    return classes[kind](len(vocab['de']), len(vocab['en']), **options)


def count_parameters(model):
    groups = dict(embedding_params=0, encoder_params=0, decoder_params=0, output_head_params=0)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = ('embedding_params' if 'embedding' in name else
               'encoder_params' if 'encoder' in name else
               'decoder_params' if 'decoder' in name else 'output_head_params')
        groups[key] += p.numel()
    groups['total_trainable_params'] = sum(groups.values())
    return groups
