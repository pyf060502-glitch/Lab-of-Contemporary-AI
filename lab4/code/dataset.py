"""Deterministic word-level de->en pipeline, without external tokenizer downloads."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
SPECIAL = ['<pad>', '<sos>', '<eos>', '<unk>']
PAD, SOS, EOS, UNK = range(4)
SIZES = {'train': 29000, 'val': 1014, 'test': 1000}


def tokenize(text):
    text = unicodedata.normalize('NFC', text).strip().lower()
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text, flags=re.UNICODE)


def detokenize(tokens):
    clean = []
    for token in tokens:
        if token == '<eos>':
            break
        if token not in ('<pad>', '<sos>'):
            clean.append(token)
    text = ' '.join(clean)
    text = re.sub(r'\s+([.,!?;:%)\]])', r'\1', text)
    return re.sub(r'([(\[])\s+', r'\1', text)


def read_split(split):
    path = ROOT / 'data/raw' / f'{split}.jsonl'
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != SIZES[split]:
        raise ValueError(f'{path}: expected {SIZES[split]} rows, got {len(rows)}')
    if any(not isinstance(row.get(k), str) or not row[k].strip()
           for row in rows for k in ('de', 'en')):
        raise ValueError(f'{path}: invalid bilingual record')
    return rows


def fingerprint(split):
    return hashlib.sha256((ROOT / 'data/raw' / f'{split}.jsonl').read_bytes()).hexdigest()


def build_vocab(rows, lang, min_freq):
    counts = Counter(t for row in rows for t in tokenize(row[lang]))
    words = SPECIAL + sorted((w for w, n in counts.items() if n >= min_freq
                              and w not in SPECIAL), key=lambda w: (-counts[w], w))
    return {w: i for i, w in enumerate(words)}


def prepare(min_freq=2):
    """Fit only on train. Called by training without reading test records."""
    if min_freq < 1:
        raise ValueError('min_freq must be positive')
    rows = read_split('train')
    vocab = {lang: build_vocab(rows, lang, min_freq) for lang in ('de', 'en')}
    folder = ROOT / 'data/processed'
    folder.mkdir(parents=True, exist_ok=True)
    for lang in vocab:
        (folder / f'vocab_{lang}.json').write_text(
            json.dumps(vocab[lang], ensure_ascii=False, indent=2), encoding='utf-8')
    return vocab


def encode(text, vocab):
    return [SOS] + [vocab.get(t, UNK) for t in tokenize(text)] + [EOS]


class ParallelDataset(Dataset):
    def __init__(self, split, vocab):
        self.rows = read_split(split)
        self.encoded = [(encode(r['de'], vocab['de']), encode(r['en'], vocab['en']))
                        for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        src, tgt = self.encoded[idx]
        return torch.tensor(src), torch.tensor(tgt), idx


def collate(batch):
    src, tgt, ids = zip(*batch)
    return (pad_sequence(src, batch_first=True, padding_value=PAD),
            torch.tensor([len(s) for s in src]),
            pad_sequence(tgt, batch_first=True, padding_value=PAD), list(ids))


def loader(split, vocab, batch_size, seed=42):
    return DataLoader(ParallelDataset(split, vocab), batch_size=batch_size,
                      shuffle=split == 'train', collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def export_stats(vocab, *, include_test=False):
    import numpy as np
    stats = {'vocab_sizes': {k: len(v) for k, v in vocab.items()}, 'splits': {}}
    for split in (SIZES if include_test else ('train', 'val')):
        rows = read_split(split)
        entry = {'count': len(rows), 'sha256': fingerprint(split)}
        for lang in vocab:
            seqs = [tokenize(r[lang]) for r in rows]
            lengths = [len(s) for s in seqs]
            entry[lang] = dict(zip(['mean', 'median', 'p95', 'p99', 'max'],
                map(float, [np.mean(lengths), *np.percentile(lengths, [50, 95, 99]), max(lengths)])))
            entry[lang]['oov_rate'] = sum(t not in vocab[lang] for s in seqs for t in s) / max(1, sum(lengths))
        stats['splits'][split] = entry
    (ROOT / 'data/processed/dataset_stats.json').write_text(
        json.dumps(stats, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-freq', type=int, default=2)
    parser.add_argument('--include-test', action='store_true',
                        help='Include test statistics only after final model selection.')
    args = parser.parse_args()
    export_stats(prepare(args.min_freq), include_test=args.include_test)
