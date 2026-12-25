"""CPU synthetic checks. No corpus reads, training experiments or output files.

Usage: python code/check_code.py
"""
import ast
from pathlib import Path
import torch
from dataset import tokenize, detokenize, collate, build_vocab
from models import build_model, count_parameters
from utils import load_config


def main():
    root = Path(__file__).resolve().parent
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for path in root.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    vocab = {'de': {str(i): i for i in range(32)}, 'en': {str(i): i for i in range(28)}}
    for path in (root / 'configs').rglob('*.yaml'):
        build_model(load_config(path), vocab)
    assert tokenize("\u00c4pfel don't.") == ['\u00e4pfel', "don't", '.']
    assert detokenize(['<sos>', 'hello', ',', 'world', '!', '<eos>', 'bad']) == 'hello, world!'
    fitted = build_vocab([{'de': 'known known rare'}], 'de', 2)
    assert 'known' in fitted and 'rare' not in fitted
    batch = [(torch.tensor([1, 4, 2]), torch.tensor([1, 5, 2]), 0),
             (torch.tensor([1, 6, 7, 2]), torch.tensor([1, 8, 9, 2]), 1)]
    src, lengths, tgt, ids = collate(batch)
    assert src.shape == (2, 4) and lengths.tolist() == [3, 4] and ids == [0, 1]
    for kind in ('rnn', 'transformer'):
        cfg = load_config(root / 'configs' / f'{kind}.yaml')
        cfg['model'].update(dim=16, layers=2, dropout=0)
        if kind == 'rnn':
            cfg['model']['hidden'] = 20
        else:
            cfg['model'].update(heads=4, ff=32)
        model = build_model(cfg, vocab)
        assert count_parameters(model)['total_trainable_params'] == sum(p.numel() for p in model.parameters())
        for tf in (0., .5, 1.):
            model.zero_grad(set_to_none=True)
            logits = model(src, lengths, tgt[:, :-1], tf)
            assert logits.shape == (2, 3, 28)
            logits.square().mean().backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.eval()
        with torch.no_grad():
            before = model(src, lengths, tgt[:, :-1])
            changed = tgt[:, :-1].clone()
            changed[:, -1] = 10
            after = model(src, lengths, changed)
            assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)
            padded = torch.nn.functional.pad(src, (0, 3))
            assert torch.allclose(before, model(padded, lengths, tgt[:, :-1]), atol=1e-5)
            output = model.greedy_decode(src, lengths, 5)
            assert output.size(0) == 2 and 0 < output.size(1) <= 5
            model.output.bias.fill_(-1000)
            model.output.bias[2] = 1000
            assert model.greedy_decode(src, lengths, 5).tolist() == [[2], [2]]
        print(f'{kind}: forward, gradients, teacher forcing, masks, padding and EOS passed')
    print('All synthetic CPU checks passed. No experiment was run.')


if __name__ == '__main__':
    main()
