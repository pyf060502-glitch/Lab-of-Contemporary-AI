"""Paired diagnostics on saved predictions. No GPU or model execution."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import csv
import json
import numpy as np
from dataset import tokenize, ROOT, read_split, fingerprint

RESULT = ROOT / 'result'
A, F = 'rnn_base_seed42', 'transformer_label_smoothing_seed42'


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(folder):
    meta = json.loads((folder/'metrics.json').read_text())
    if meta['test_sha256'] != fingerprint('test'):
        raise ValueError('Inconsistent test split')
    rows = sorted((json.loads(s) for s in (folder/'predictions.jsonl').read_text(
        encoding='utf8').splitlines()), key=lambda r:r['idx'])
    raw = read_split('test')
    if len(rows) != len(raw) or any(r['idx'] != i or r['src'] != raw[i]['de']
            or r['ref_tokens'] != tokenize(raw[i]['en']) for i,r in enumerate(rows)):
        raise ValueError('Sample alignment failed')
    stats = np.array([features(r) for r in rows], dtype=float)
    if abs(summary(stats.sum(0))[0] - meta['bleu4']) > 1e-6:
        raise ValueError('Reconstructed corpus BLEU differs from saved score')
    return rows, stats


def has_run(tokens):
    return any(w.isalpha() and len(list(g)) >= 3 for w,g in groupby(tokens))


def features(r):
    # Single reference, clipped counts and per-sentence denominators as in NLTK.
    ref, hyp = r['ref_tokens'], r['hyp_tokens']
    result = [len(ref), len(hyp)]
    for n in range(1, 5):
        def grams(seq):
            return Counter(zip(*(seq[i:] for i in range(n))))
        result.extend([sum((grams(ref) & grams(hyp)).values()), max(1,len(hyp)-n+1)])
    run = has_run(hyp)
    return result + [r['bertscore_f1'], r['rougeL'], r['repetition_rate'] > 0,
                     run, '<unk>' in hyp, r['repetition_rate'], 1]


def summary(total):
    ref, hyp = total[:2]
    bp = np.exp(np.minimum(0, 1-ref/np.maximum(hyp,1)))
    precision = total[2:10:2] / total[3:10:2]
    return np.array([100*bp*np.prod(precision, axis=0)**.25, *(total[10:-1]/total[-1])])


KEYS = ['bleu4','bertscore_f1','rougeL','repeated_trigram_sentences',
        'consecutive_word_sentences','unk_sentences','mean_repeat_rate']


def compare(left, right, dest, trials=2000):
    a, x = read(left)
    b, y = read(right)
    vocab = json.loads((ROOT/'data/processed/vocab_de.json').read_text(encoding='utf8'))
    flags = np.array([any(t not in vocab for t in tokenize(r['src'])) for r in a])
    lens = np.array([r['src_length'] for r in a])
    buckets = []
    for lo, hi in [(0,10),(11,14),(15,18),(19,np.inf)]:
        for oov in (False,True):
            mask = (lens>=lo) & (lens<=hi) & (flags==oov)
            for folder, vals in [(left,x),(right,y)]:
                metrics = summary(vals[mask].sum(0)) if mask.any() else [None]*len(KEYS)
                buckets.append(dict(model=str(folder.relative_to(RESULT)), min_len=lo,
                                    max_len=hi, source_oov=oov, count=int(mask.sum()),
                                    **dict(zip(KEYS,metrics))))
    write(dest/'length_oov.csv', buckets)
    paired, transitions = [], []
    for i,(r,s) in enumerate(zip(a,b)):
        row = dict(idx=i, source_oov=flags[i], src=r['src'], ref=r['ref'],
                   left=r['hyp'], right=s['hyp'], delta_f1=y[i,10]-x[i,10],
                   delta_sentence_bleu=s['sentence_bleu4']-r['sentence_bleu4'])
        for j,key in enumerate(KEYS[3:6],12):
            row[key] = f'{int(x[i,j])}->{int(y[i,j])}'
        paired.append(row)
    write(dest/'paired.csv',paired)
    for key in KEYS[3:6]:
        for change in ('1->0','0->1','1->1','0->0'):
            d = [r['delta_f1'] for r in paired if r[key]==change]
            transitions.append(dict(flag=key, transition=change, count=len(d),
                f1_up=sum(t>0 for t in d), f1_down=sum(t<0 for t in d),
                f1_equal=sum(t==0 for t in d), mean_delta_f1=np.mean(d) if d else None))
    write(dest/'transitions.csv', transitions)
    # Resample sentence pairs together and recompute corpus BLEU on each replicate.
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(0,trials,100):
        ids = rng.integers(len(a),size=(min(100,trials-_),len(a)))
        draws.append(summary(y[ids].sum(1).T)-summary(x[ids].sum(1).T))
    low, high = np.percentile(np.concatenate(draws,1),[2.5,97.5],axis=1)
    rows = [dict(metric=k,left=str(left.relative_to(RESULT)),right=str(right.relative_to(RESULT)),
                 left_value=u,right_value=v,right_minus_left=v-u,low95=l,high95=h,
                 paired_draws=trials,seed=42) for k,u,v,l,h in
            zip(KEYS,summary(x.sum(0)),summary(y.sum(0)),low,high)]
    write(dest/'bootstrap.csv',rows)


if __name__ == '__main__':
    compare(RESULT/A, RESULT/F, RESULT/'paired_analysis')
