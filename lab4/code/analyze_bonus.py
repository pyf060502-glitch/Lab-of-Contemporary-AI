"""Run after bonus.py test. Diagnostics use fixed samples, not outcome-based filters."""
import csv
import json
import os
import time
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from bonus import A, NAMES, CONFIGS, DEVICE, OUT, RESULT, build_model, load, read
from dataset import loader, tokenize, PAD
from decoding import beam_decode
from evaluate_bonus import table, identity
from utils import seed_all, synchronize, save_json

DEST = RESULT / 'bonus_analysis'


def save(fig, name):
    folder = DEST / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def sample(data, idx):
    x, y, _ = data[idx]
    return x[None].to(DEVICE), torch.tensor([len(x)]), y[None].to(DEVICE)


@torch.no_grad()
def alignment(g, h, data, idx):
    src, lens, tgt = sample(data, idx)
    row = data.rows[idx]
    xs = ['SOS', *tokenize(row['de']), 'EOS']
    ys = [*tokenize(row['en']), 'EOS']
    matrices = []
    for name in (g, h):
        model, _ = load(name)
        _, weights = model(src, lens, tgt[:, :-1], return_attn=True)
        if name == g:
            matrices.append(weights[0].cpu())
        else:
            layers = torch.stack(weights)[:, 0].cpu()
            head_entropy = entropy(layers).mean(-1)
            matrices.extend([layers[0, 0], layers[-1, 0]])
    save_json(DEST/'alignment.json', dict(idx=idx, source=xs, target=ys,
              lstm=matrices[0].tolist(), heads=layers.tolist(), entropy=head_entropy.tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), layout='constrained')
    for ax, matrix, title in zip(axes.flat, matrices, ['LSTM', 'First layer, head 1', 'Last layer, head 1']):
        ax.imshow(matrix, aspect='auto', cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(xs)), xs, rotation=90, fontsize=7)
        ax.set_yticks(range(len(ys)), ys, fontsize=7)
        ax.set_title(title + ' | reference prefix')
    ax = axes[1, 1]
    fig.colorbar(ax.imshow(head_entropy, cmap='viridis'), ax=ax)
    ax.set(xlabel='Head (zero-based)', ylabel='Layer (zero-based)', title='Mean entropy on this sentence (nats)')
    save(fig, 'fig1_attention_alignment_and_entropy')


@torch.backends.cudnn.flags(enabled=False)  # Evaluation-mode LSTMs need native backward.
def gradients(g, h, vocab):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    rows, norms = [], []
    batches = loader('val', vocab, 32)
    for name in (A, g, h):
        model, _ = load(name)
        captured = []
        hook = model.src_embedding.register_forward_hook(lambda m, args, out: captured.append(out))
        curves = []
        for x, lens, y, ids in batches:
            keep = lens >= 20  # exclude SOS/EOS from the threshold of 18 words
            if not keep.any():
                continue
            x, lens, y = x[keep].to(DEVICE), lens[keep], y[keep].to(DEVICE)
            logits = model(x, lens, y[:, :-1])
            targets = y[:, 1:]
            losses = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1),
                                     ignore_index=PAD, reduction='none').view_as(targets)
            loss = (losses.sum(1) / y[:, 1:].ne(PAD).sum(1)).sum()
            grad = torch.autograd.grad(loss, captured.pop())[0].norm(dim=-1).cpu().numpy()
            for values, length in zip(grad, lens.tolist()):
                curves.append(np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, length-2), values[1:length-1]))
        hook.remove()
        mean = np.mean(curves, axis=0)
        rows.extend(dict(model=name, percent=i, mean_norm=v, samples=len(curves)) for i,v in enumerate(mean))
        axes[0].plot(mean, label=name.removesuffix('_seed42'))
    # Replay the initial training batch, before any update or clipping.
    for cfg in CONFIGS[2:5]+CONFIGS[6:]:
        seed_all(cfg['seed'])
        model = build_model(cfg, vocab).to(DEVICE)
        x, lens, y, _ = next(iter(loader('train', vocab, 128)))
        y = y.to(DEVICE)
        logits = model(x.to(DEVICE), lens, y[:, :-1])
        F.cross_entropy(logits.flatten(0, 1), y[:, 1:].reshape(-1), ignore_index=PAD,
                        label_smoothing=.1).backward()
        values = []
        for part in ('encoder', 'decoder'):
            for i, layer in enumerate(getattr(model, part)):
                norm = torch.stack([p.grad.square().sum() for p in layer.parameters()]).sum().sqrt().item()
                values.append(norm)
                norms.append(dict(model=cfg['experiment'], stack=part, layer=i+1, norm=norm))
        axes[1].plot(['E1','E2','E3','D1','D2','D3'], values, marker='o', label=cfg['model']['variant'])
    table(DEST/'source_gradients.csv', rows)
    table(DEST/'initial_gradients.csv', norms)
    axes[0].set(xlabel='Relative source position (%)', ylabel='Mean embedding gradient norm')
    axes[1].set(xlabel='Block', ylabel='Initial gradient norm before clipping')
    for ax in axes:
        ax.legend(fontsize=8)
    save(fig, 'fig2_gradient_flow_diagnostics')


@torch.inference_mode()
def timing(h, vocab):
    batches = loader('test', vocab, 32)
    x, lens, _, _ = next(iter(batches))
    x = x.to(DEVICE)
    curves, throughput = [], []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for name, cache, label in [(A, False, 'LSTM'), (h, False, 'Full prefix'), (h, True, 'KV cache')]:
        model, _ = load(name)
        def decode(src, lengths, steps, fixed):
            if name != A:
                return model.greedy_decode(src, lengths, steps, use_kv_cache=cache, fixed_steps=fixed)
            if not fixed:
                return model.greedy_decode(src, lengths, steps)
            state = model.encode(src, lengths)
            token = src.new_ones(len(src), 1)
            for _ in range(steps):
                logits, state = model.step(token, state)
                token = logits[..., 2:].argmax(-1) + 2
            return token
        decode(x, lens, 10, True)
        values = []
        for n in range(5, 51, 5):
            times = []
            for _ in range(5):
                synchronize(DEVICE)
                start = time.perf_counter()
                decode(x, lens, n, True)
                synchronize(DEVICE)
                times.append(1000*(time.perf_counter()-start))
            values.append(median(times))
            curves.append(dict(model=name, implementation=label, steps=n, median_ms=values[-1]))
        axes[0,0].plot(range(5,51,5), values, label=label)
        mode = 'greedy' if name == A or cache else 'uncached'
        with (DEST/name/'benchmark.csv').open() as f:
            rate = next(float(r['sentences_per_sec']) for r in csv.DictReader(f) if r['mode']==mode)
        throughput.append(dict(model=name, implementation=label, sentences_per_sec=rate))
        axes[0,1].bar(label, rate)
    table(DEST/'latency.csv', curves)
    table(DEST/'throughput.csv', throughput)
    axes[0,0].set(xlabel='Forced steps', ylabel='Encode + decode (ms), batch 32')
    axes[0,0].legend()
    axes[0,1].set_ylabel('Test sentences/s (natural EOS)')
    with (OUT/'validation.csv').open() as f:
        scan = [r for r in csv.DictReader(f) if r['model']==h and r['copy']=='False'
                and r['no_repeat_ngram_size']=='0' and r.get('block_runs','False')=='False']
    ax = axes[1,0]
    twin = ax.twinx()
    for alpha, color in [('0.','C0'), ('0.6','C1'), ('1.','C2')]:
        points = [r for r in scan if float(r['alpha'])==float(alpha)]
        widths = [int(r['beam_size']) for r in points]
        scores = [float(r['val_bleu4']) for r in points]
        ax.plot(widths, scores, color=color, label=f'alpha={alpha}')
        twin.plot(widths, [float(r['length_ratio']) for r in points], '--', color=color)
        axes[1,1].scatter([float(r['sentences_per_sec']) for r in points], scores, color=color)
    ax.set(xlabel='Beam width', ylabel='Validation BLEU-4')
    twin.set_ylabel('Length ratio (dashed)')
    ax.legend()
    axes[1,1].set(xlabel='Validation sentences/s', ylabel='Validation BLEU-4')
    save(fig, 'fig3_kv_cache_and_decoding_pareto')


@torch.inference_mode()
def trace(g, data, lock, idx):
    src, lens, _ = sample(data, idx)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout='constrained')
    rows = []
    for ax, name in zip(axes, (A, g)):
        model, vocab = load(name)
        inverse = {i:w for w,i in vocab['en'].items()}
        selected = lock['policies'][g]['selected']
        opts = {} if name == A else {k:selected[k] for k in ('beam_size','alpha','no_repeat_ngram_size')}
        if name != A and selected.get('block_runs'):
            opts['word_mask'] = torch.tensor([inverse[i].isalpha() for i in range(len(inverse))],
                                             device=DEVICE)
        ids = beam_decode(model, src, lens, **opts)
        prefix = torch.cat((torch.ones_like(ids[:,:1]), ids[:,:-1]), 1)
        # Raw model distribution along the selected path, before beam constraints.
        p = model(src, lens, prefix)[0].softmax(-1)
        top, tokens = p.topk(3)
        labels = [inverse[i] for i in ids[0].tolist()]
        for t, word in enumerate(labels):
            rows.append(dict(model=name, idx=idx, step=t+1, token=word, entropy=entropy(p[t]).item(),
                             top3=[(inverse[i],v) for i,v in zip(tokens[t].tolist(),top[t].tolist())]))
        ax.plot(entropy(p).cpu(), color='C0')
        ax.set_xticks(range(len(labels)), labels, rotation=45)
        ax.set(title=name, ylabel='Entropy (nats)')
        right = ax.twinx()
        right.plot(top[:,0].cpu(), color='C1', marker='.')
        right.set(ylabel='Top-1 probability', ylim=(0,1))
    save_json(DEST/'trace.json', rows)
    save(fig, 'fig4_generation_process_trace')


def analyze():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    lock = read(OUT/'selection.json')
    if lock['weights'] != identity():
        raise ValueError('Checkpoint mismatch')
    g, h = lock['finalists']
    from diagnostics import benchmark, intervention
    for name in dict.fromkeys([A, 'transformer_label_smoothing_seed42', *NAMES]):
        model, words = load(name)
        benchmark(model, words, name, lock['policies'].get(name))
        if name not in (A, NAMES[5]):
            intervention(model, words, name, DEVICE)
        del model
    _, vocab = load(g, 'cpu')
    data = loader('test', vocab, 1).dataset
    alignment(g, h, data, 959)
    gradients(g, h, vocab)
    timing(h, vocab)
    trace(g, data, lock, 896)
    rows = []
    for name in (A, g, NAMES[2], NAMES[4]):
        for mode, folder in [('greedy', RESULT/name), ('selected', OUT/name/'selected')]:
            for line in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines():
                r = json.loads(line)
                if r['idx'] in (210, 401, 896, 959):
                    rows.append(dict(model=name, mode=mode, **r))
    save_json(DEST/'cases.json', rows)


if __name__ == '__main__':
    analyze()
