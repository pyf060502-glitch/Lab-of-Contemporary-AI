"""Compare validation tuning records and optionally final test artifacts."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_figure(fig, folder, name):
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', nargs='+', required=True,
                        help='Result directories. Pass only validation-selected finalists when using --test.')
    parser.add_argument('--test', action='store_true', help='Include existing final test artifacts')
    parser.add_argument('--output', default=str(ROOT / 'result/comparison'))
    args = parser.parse_args()
    output = Path(args.output)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    summary, buckets, predictions = [], [], {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    test_policy = None
    for value in args.results:
        folder = Path(value)
        name = folder.name
        meta = read(folder / 'metadata.json')
        if meta.get('status') != 'complete':
            raise ValueError(f'{name}: training incomplete')
        history = pd.read_csv(folder / 'history.csv')
        nparams = meta['parameters']['total_trainable_params']
        row = dict(experiment=name, parameters=nparams, best_epoch=meta['best_epoch'],
                   val_bleu4=meta['best_val_bleu4'], val_loss=meta['best_val_loss'],
                   mean_epoch_time_sec=history.epoch_train_time_sec.mean(),
                   peak_gpu_memory_bytes=meta['peak_gpu_memory_bytes'])
        line, = axes[0].plot(history.epoch, history.val_loss, label=name)
        axes[0].plot(history.epoch, history.train_loss, '--', color=line.get_color(), alpha=.6)
        axes[1].plot(history.cumulative_wall_time_sec, history.val_bleu4, label=name)
        if args.test:
            metrics = read(folder / 'metrics.json')
            if metrics['checkpoint_epoch'] != meta['best_epoch']:
                raise ValueError(f'{name}: metrics do not match the selected epoch')
            policy = (metrics['decode'], metrics['test_sha256'], meta['data_hashes'])
            if test_policy is not None and policy != test_policy:
                raise ValueError('Cannot compare different decoding or data policies')
            test_policy = policy
            row.update({k: metrics[k] for k in ('bleu1', 'bleu2', 'bleu4', 'rougeL',
                'bertscore_f1', 'length_ratio', 'repetition_rate', 'sentences_per_sec')})
            buckets.extend(dict(experiment=name, **r) for r in read(folder / 'length_buckets.json'))
            predictions[name] = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        summary.append(row)
    axes[0].set(xlabel='Epoch', ylabel='Token NLL (dashed: train; solid: validation)')
    axes[1].set(xlabel='Cumulative train + validation time (s)', ylabel='Validation BLEU-4 (%)')
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=.25)
    frame = pd.DataFrame(summary)
    if args.test and (frame.parameters.max() - frame.parameters.min()) / frame.parameters.max() > .02:
        raise ValueError('Finalists exceed the 2% parameter matching tolerance')
    save_figure(fig, figures, 'convergence' if args.test else 'tuning_convergence')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    frame.plot.bar(x='experiment', y='mean_epoch_time_sec', ax=axes[0], legend=False)
    frame.plot.bar(x='experiment', y='val_bleu4', ax=axes[1], legend=False)
    axes[0].set(ylabel='Mean training time per epoch (s)', xlabel='')
    axes[1].set(ylabel='Best validation BLEU-4 (%)', xlabel='')
    save_figure(fig, figures, 'finalist_efficiency' if args.test else 'validation_efficiency')
    if not args.test:
        frame.to_csv(output / 'tuning_ablation.csv', index=False)
        print('Validation-only summary saved. Select finalists before test evaluation.')
        return
    frame.to_csv(output / 'summary_metrics.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    scaled = frame.set_index('experiment')[['bleu1', 'bleu2', 'bleu4', 'rougeL', 'bertscore_f1']].copy()
    scaled[['rougeL', 'bertscore_f1']] *= 100
    scaled.plot.bar(ax=ax)
    ax.set(ylabel='Score (all metrics scaled by 100)', xlabel='')
    save_figure(fig, figures, 'test_metrics')
    bucket_frame = pd.DataFrame(buckets)
    bucket_frame.to_csv(output / 'length_buckets.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name, group in bucket_frame.groupby('experiment', sort=False):
        for ax, metric in zip(axes, ('bleu4', 'bertscore_f1')):
            ax.plot(group.bucket, group[metric], marker='o', label=name)
            ax.set(xlabel='Source token length', ylabel=metric)
            for x, y, count in zip(group.bucket, group[metric], group['count']):
                if pd.notna(y):
                    ax.annotate(f'n={count}', (x, y), fontsize=7)
            ax.legend(fontsize=7)
    save_figure(fig, figures, 'length_buckets')
    # Rank observed contrasts, never assign linguistic causes automatically.
    names = list(predictions)
    if len(names) >= 2:
        first = {r['idx']: r for r in predictions[names[0]]}
        second = {r['idx']: r for r in predictions[names[1]]}
        if first.keys() != second.keys():
            raise ValueError('Prediction sample indices do not match')
        candidates = sorted(first, key=lambda i: abs(first[i]['sentence_bleu4'] - second[i]['sentence_bleu4']), reverse=True)
        chosen = list(dict.fromkeys([min(first, key=lambda i: first[i]['src_length']),
            max(first, key=lambda i: first[i]['src_length']),
            max(first, key=lambda i: first[i]['repetition_rate']),
            max(first, key=lambda i: first[i]['hyp_tokens'].count('<unk>'))] + candidates))[:6]
        lines = ['# Translation cases', '', 'Automatically selected diagnostic candidates. Linguistic causes require human review.', '']
        for idx in chosen:
            row = first[idx]
            lines += [f'## Sample {idx}', '', f'SRC: {row["src"]}', '', f'REF: {row["ref"]}', '']
            for name in names:
                item = next(r for r in predictions[name] if r['idx'] == idx)
                lines += [f'{name}: {item["hyp"]}', '',
                          f'Sentence BLEU-4: {item["sentence_bleu4"]:.2f}; BERTScore F1: {item["bertscore_f1"]:.4f}', '']
        (output / 'cases.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
