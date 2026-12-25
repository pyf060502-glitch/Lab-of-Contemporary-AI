"""Aggregate the completed bonus runs after downloading their artifacts."""
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bonus import RESULT, NAMES, read
from paired_analysis import compare, write


def main():
    dest = RESULT / 'bonus_comparison'
    pairs = []
    for seed in (42, 123, 2026):
        def score(kind):
            meta = read(RESULT / f'transformer_{kind}_seed{seed}' / 'metadata.json')
            if meta['status'] != 'complete' or meta['seed'] != seed:
                raise ValueError(f'Incomplete pair for seed {seed}')
            return meta['best_val_bleu4']
        d, f = score('base'), score('label_smoothing')
        pairs.append(dict(seed=seed, base=d, smoothing=f, delta=f-d))
    write(dest/'seed_pairs.csv', pairs)
    write(dest/'seed_summary.csv', [
        dict(metric=k, n=len(pairs), mean=mean(p[k] for p in pairs),
             sample_sd=stdev(p[k] for p in pairs)) for k in ('base','smoothing','delta')])
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, indices, labels in [(axes[0], [5,0,1], ['Fixed','Luong','Bahdanau']),
                                (axes[1], [2,3,6,7,4], ['Post-LN','Pre-LN','RMS','+RoPE','+SwiGLU'])]:
        values = []
        for i, label in zip(indices, labels):
            folder = RESULT / NAMES[i]
            m, t = read(folder/'metadata.json'), read(folder/'metrics.json')
            if m['best_epoch'] != t['checkpoint_epoch'] or t['sample_count'] != 1000:
                raise ValueError(folder)
            rows.append(dict(model=NAMES[i], parameters=m['parameters']['total_trainable_params'],
                             best_epoch=m['best_epoch'], val_bleu4=m['best_val_bleu4'],
                             test_bleu4=t['bleu4'], bertscore=t['bertscore_f1']))
            values.append(t['bleu4'])
        bars = ax.bar(labels, values)
        ax.bar_label(bars, fmt='%.2f')
        ax.set_ylim(0, max(values)*1.15)
        ax.set_ylabel('Test BLEU-4 (greedy)')
    write(dest/'architecture.csv', rows)
    for ext in ('png','pdf'):
        fig.savefig(dest/f'architecture.{ext}', dpi=300)
    plt.close(fig)
    for i,j in [(5,0),(5,1),(3,6),(6,7),(7,4)]:
        compare(RESULT/NAMES[i], RESULT/NAMES[j], dest/f'{NAMES[i]}_vs_{NAMES[j]}')


if __name__ == '__main__':
    main()
