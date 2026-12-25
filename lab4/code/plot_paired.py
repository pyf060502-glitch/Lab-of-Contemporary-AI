"""Draw the frozen-checkpoint diagnostics from CSV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]/'result/paired_analysis'


def rows(path):
    with (root/path).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11,8), layout='constrained')
    data = rows('length_oov.csv')
    for name,color in [('LSTM','#2563a8'),('Transformer','#bf5220')]:
        for oov,style in [('True','--'),('False','-')]:
            group = [r for r in data if r['source_oov']==oov and
                     r['model'].startswith('rnn' if name=='LSTM' else 'transformer')]
            axes[0,0].plot(range(4),[float(r['bleu4']) for r in group],style,marker='o',
                           color=color,label=name+(' + OOV' if oov=='True' else ''))
    axes[0,0].set_xticks(range(4),['<=10','11-14','15-18','19+'])
    axes[0,0].set(title='Test BLEU-4 by source length',ylabel='BLEU-4')
    axes[0,0].legend(fontsize=8)
    data = rows('transitions.csv')
    for j,change in enumerate(['1->0','0->1']):
        vals = [int(r['count']) for r in data if r['transition']==change]
        bars = axes[0,1].bar(np.arange(3)+.36*(j-.5),vals,.36,label=['LSTM only','Transformer only'][j])
        axes[0,1].bar_label(bars)
    axes[0,1].set_xticks(range(3),['3-gram','Word run','UNK'])
    axes[0,1].set(title='Test sentences with each flag',ylim=(0,125))
    axes[0,1].legend(fontsize=8)
    data = rows('validation_repetition.csv')
    for key,label in [('repeated_trigram_sentences','Repeated 3-gram'),('consecutive_word_sentences','Word run')]:
        axes[1,0].plot(range(4),[100*float(r[key]) for r in data],marker='o',label=label)
    axes[1,0].set_xticks(range(4),['None','Run limit','3-gram','Both'])
    axes[1,0].set(title='LSTM validation: decoding constraints',ylabel='Sentences (%)')
    axes[1,0].legend(fontsize=8)
    data = rows('transformer_label_smoothing_seed42/occlusion_mean.csv')
    bars = axes[1,1].bar([r['condition'] for r in data],[float(r['mean_logp_drop']) for r in data])
    axes[1,1].bar_label(bars,fmt='%.3f')
    axes[1,1].set(title='Transformer validation: source masking',ylabel='Mean log probability drop (nats)')
    for ext in ('png','pdf'):
        fig.savefig(root/f'diagnostics.{ext}',dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
