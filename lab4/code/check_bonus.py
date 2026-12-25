"""CPU correctness checks only. No optimizer updates or test-set reads."""
import torch
from bonus import CONFIGS, build_model, count_parameters
from dataset import read_split, build_vocab, loader
from decoding import beam_decode, block_trigrams, block_runs


def check():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train = read_split('train')
    vocab = {k: build_vocab(train, k, 2) for k in ('de', 'en')}
    real = next(iter(loader('val', vocab, 3)))
    x = torch.tensor([[1, 4, 2, 0], [1, 6, 8, 2]])
    length = torch.tensor([3, 4])
    y = torch.tensor([[1, 8, 9], [1, 7, 6]])
    scores = torch.zeros(1, 10)
    block_trigrams(scores, torch.tensor([[4, 5, 6, 4, 5]]))
    assert scores[0, 6].isneginf() and scores.isneginf().sum() == 1
    scores = torch.zeros(3, 10)
    block_runs(scores, torch.tensor([[4,4],[4,5],[3,3]]), torch.arange(10) >= 4)
    assert scores[0,4].isneginf() and scores.isneginf().sum() == 1
    for cfg in CONFIGS:
        model = build_model(cfg, vocab)
        total = count_parameters(model)['total_trainable_params']
        assert abs(total / 7500860 - 1) <= .02
        logits = model(x, length, y, cfg['training']['teacher_forcing_start'])
        logits.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            logits, maps = model(x, length, y, return_attn=True)
            for matrix in maps if isinstance(maps, list) else [maps]:
                assert matrix[0, ..., -1].eq(0).all()
                torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))
            changed = y.clone()
            changed[:, -1] = 11
            torch.testing.assert_close(logits[:, :-1], model(x, length, changed)[:, :-1])
            torch.testing.assert_close(logits, model(torch.nn.functional.pad(x, (0, 2)), length, y))
            for src, lens in [(x, length), real[:2]]:
                greedy = model.greedy_decode(src, lens)
                assert torch.equal(greedy, beam_decode(model, src, lens))
                if isinstance(maps, list):
                    assert torch.equal(greedy, model.greedy_decode(src, lens, use_kv_cache=False))
                beam = beam_decode(model, src, lens, max_len=6, beam_size=3, alpha=.6)
                for i in range(len(src)):
                    single = beam_decode(model, src[i:i+1], lens[i:i+1], max_len=6,
                                         beam_size=3, alpha=.6)
                    assert torch.equal(beam[i][beam[i]!=0], single[single!=0])
        print(cfg['experiment'], total, 'OK')


if __name__ == '__main__':
    check()
