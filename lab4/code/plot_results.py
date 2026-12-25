"""Plot training records only; no model execution or invented results."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def plot_run(folder):
    folder = Path(folder)
    frame = pd.read_csv(folder / 'history.csv')
    output = folder / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, columns, label in zip(axes.flat,
            [('train_loss', 'val_loss'), ('train_ppl', 'val_ppl'), ('val_bleu4',), ('lr',)],
            ['Token NLL', 'Perplexity (exp NLL, capped at exp(80))', 'Validation BLEU-4 (%)', 'Learning rate']):
        for column in columns:
            ax.plot(frame.epoch, frame[column], label=column)
        ax.set(xlabel='Epoch', ylabel=label)
        ax.grid(alpha=.25)
        ax.legend()
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'training_curves.{suffix}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', required=True)
    plot_run(parser.parse_args().result)
