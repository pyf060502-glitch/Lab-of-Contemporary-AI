"""Entry point: python code/bonus.py check|train|select|test|analyze|all.

References: Bahdanau et al. (2015), arXiv:1409.0473; Luong et al. (2015),
1508.04025; Vaswani et al. (2017), 1706.03762; Xiong et al. (2020),
2002.04745; Zhang & Sennrich (2019), 1910.07467; Su et al. (2021),
2104.09864; Shazeer (2020), 2002.05202; Wu et al. (2016), 1609.08144;
Jean et al. (2015), 1412.2007; Koehn & Knowles (2017), 1706.03872.
"""
import argparse
import json
import sys
from unittest.mock import patch

import torch
from dataset import ROOT, fingerprint, build_vocab, read_split
from models import build_model as baseline, count_parameters
from models.attention import AttentionLSTM
from models.custom_transformer import CustomTransformer
from utils import load_config, save_json

CONFIG = ROOT / 'code/configs'
PATHS = [CONFIG / 'rnn_attention.yaml'] + [
    CONFIG / 'bonus' / (name + '.yaml') for name in
    ('rnn_bahdanau_attn', 'custom_tf_classic', 'custom_tf_preln', 'custom_tf_modern')]
PATHS += [CONFIG/'bonus'/(v+'.yaml') for v in ('rnn_fixed','custom_tf_rms','custom_tf_rope')]
SEEDS = [CONFIG/'bonus'/f'{kind}_{seed}.yaml' for seed in (123,2026)
         for kind in ('base','smooth')]
CONFIGS = [load_config(p) for p in PATHS]
NAMES = [c['experiment'] for c in CONFIGS]
A = 'rnn_base_seed42'
F = 'transformer_label_smoothing_seed42'
RESULT = ROOT / 'result'
OUT = RESULT / 'bonus_decoding'
DEVICE = torch.device('cuda')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkpoint(name):
    return ROOT / 'checkpoints' / name / 'best.pt'


def build_model(cfg, vocab):
    opts = cfg['model'].copy()
    kind = opts.pop('type')
    classes = {'rnn_attention': AttentionLSTM, 'custom_transformer': CustomTransformer}
    if kind not in classes:
        return baseline(cfg, vocab)
    return classes[kind](len(vocab['de']), len(vocab['en']), **opts)


def load(name, device=DEVICE):
    state = torch.load(checkpoint(name), map_location='cpu', weights_only=True)
    cfg = state['config']
    if cfg['experiment'] != name or any(fingerprint(k) != v for k, v in state['data_hashes'].items()):
        raise ValueError(f'{name}: inconsistent data or experiment')
    if name in NAMES and cfg != CONFIGS[NAMES.index(name)]:
        raise ValueError(f'{name}: configuration changed')
    meta = read(RESULT / name / 'metadata.json')
    if meta['status'] != 'complete' or meta['best_epoch'] != state['epoch']:
        raise ValueError(f'{name}: incomplete run or wrong checkpoint')
    model = build_model(cfg, state['vocab'])
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state['vocab']


def finalists():
    def key(name):
        meta = read(RESULT / name / 'metadata.json')
        return meta['best_val_bleu4'], -meta['best_val_loss']
    return max(NAMES[:2], key=key), max(NAMES[2:5]+NAMES[6:], key=key)


def training_vocab(min_freq):
    rows = read_split('train')
    return {lang: build_vocab(rows, lang, min_freq) for lang in ('de', 'en')}


def train_all():
    import train
    from plot_results import plot_run
    for path in PATHS + SEEDS:
        cfg = load_config(path)
        name = cfg['experiment']
        folder = RESULT / name
        if checkpoint(name).exists():
            load(name, 'cpu')  # Only skip a matching completed run.
        else:
            # Scope dependency injection to this CLI call; baseline files stay intact.
            argv = ['train.py', '--config', str(path), '--device', 'cuda']
            with (patch.object(train, 'build_model', build_model),
                  patch.object(train, 'prepare', training_vocab),
                  patch.object(sys, 'argv', argv)):
                train.main()
        plot_run(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check', 'train', 'select', 'test', 'analyze', 'all'])
    args = parser.parse_args()
    if args.stage in ('check', 'train', 'all'):
        from check_bonus import check
        check()
        if args.stage == 'check':
            return
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA-enabled GPU is required for this stage.')
    if args.stage in ('train', 'all'):
        train_all()
    if args.stage in ('select', 'test', 'all'):
        from evaluate_bonus import select, test
        if args.stage != 'test':
            select()
        if args.stage != 'select':
            test()
    if args.stage in ('analyze', 'all'):
        from analyze_bonus import analyze
        analyze()


if __name__ == '__main__':
    main()
