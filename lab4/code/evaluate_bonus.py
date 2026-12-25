"""Select on validation only. Freeze checkpoint identities before test evaluation."""
import csv
import hashlib
import json
import time
import torch
from bonus import A, F, NAMES, OUT, RESULT, DEVICE, load, read, checkpoint, finalists
from dataset import loader, tokenize, detokenize, fingerprint
from decoding import beam_decode, align
from evaluate import words, predict
from metrics import bleu, full_metrics, repeat_rate, sentence_score
from utils import save_json, synchronize
from paired_analysis import has_run, compare


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identity():
    return {name: hashlib.sha256(checkpoint(name).read_bytes()).hexdigest()
            for name in [A, F, *NAMES]}


@torch.inference_mode()
def generate(model, batches, vocab, policy, copy=False):
    inverse = {i: w for w, i in vocab['en'].items()}
    policy = dict(policy)
    if policy.pop('block_runs', False):
        policy['word_mask'] = torch.tensor([inverse[i].isalpha() for i in range(len(inverse))],
                                           device=DEVICE)
    rows = []
    synchronize(DEVICE)
    start = time.perf_counter()
    for src, lens, _, indices in batches:
        src = src.to(DEVICE)
        ids = beam_decode(model, src, lens, **policy)
        positions = align(model, src, lens, ids).tolist() if copy else None
        for j, (idx, seq) in enumerate(zip(indices, ids.tolist())):
            pair = batches.dataset.rows[idx]
            source = tokenize(pair['de'])
            tokens = words(seq, inverse)
            original = tokens.copy()
            if copy:
                for t, word in enumerate(tokens):
                    if word == '<unk>':
                        tokens[t] = source[positions[j][t]-1]
            rows.append(dict(idx=idx, src=pair['de'], ref=pair['en'], src_length=len(source),
                             ref_tokens=tokenize(pair['en']), hyp_tokens=tokens,
                             before_copy=original, unk_count=original.count('<unk>')))
    synchronize(DEVICE)
    return rows, time.perf_counter() - start


def select():
    g, h = finalists()
    # H1 and H3 remain fixed landmarks even when H2 wins on validation.
    names = list(dict.fromkeys([A, g, NAMES[2], NAMES[4], h]))
    scan, winners = [], {}
    for name in names:
        model, vocab = load(name)
        batches = loader('val', vocab, 32)
        options = []
        def trial(policy, copy=False):
            rows, sec = generate(model, batches, vocab, policy, copy)
            refs = [r['ref_tokens'] for r in rows]
            hyps = [r['hyp_tokens'] for r in rows]
            score = bleu(refs, hyps)['bleu4']
            entry = dict(model=name, **policy, copy=copy, val_bleu4=score,
                         consecutive_word_sentences=sum(map(has_run,hyps))/len(rows),
                         repeated_trigram_sentences=sum(repeat_rate(t)>0 for t in hyps)/len(rows),
                         length_ratio=sum(map(len, hyps))/sum(map(len, refs)),
                         sentences_per_sec=len(rows)/sec)
            scan.append(entry)
            options.append(entry)
            table(OUT/'validation.csv', scan)
            print(entry, flush=True)

        for width in (1, 3, 5, 8, 12):
            for alpha in (0., .6, 1.):
                trial(dict(beam_size=width, alpha=alpha, no_repeat_ngram_size=0, block_runs=False))
        best = max(options, key=lambda z: z['val_bleu4'])
        base = {k: best[k] for k in ('beam_size', 'alpha', 'no_repeat_ngram_size', 'block_runs')}
        for n in (0, 3):
            for runs in (False, True):
                policy = dict(base, no_repeat_ngram_size=n, block_runs=runs)
                if n or runs:
                    trial(policy)
                if name != A:
                    trial(policy, True)
        winners[name] = dict(base=base, selected=max(options, key=lambda z: z['val_bleu4']))
    save_json(OUT/'selection.json', dict(weights=identity(), val=fingerprint('val'),
                                         finalists=[g, h], policies=winners))


def report(folder, rows, elapsed, name, policy, mode):
    refs = [r['ref_tokens'] for r in rows]
    hyps = [r['hyp_tokens'] for r in rows]
    scores, f1, rouge = full_metrics(refs, hyps)
    for row, b, r in zip(rows, f1, rouge):
        row.update(hyp=detokenize(row['hyp_tokens']), bertscore_f1=b, rougeL=r,
                   sentence_bleu4=sentence_score(row['ref_tokens'], row['hyp_tokens']),
                   repetition_rate=repeat_rate(row['hyp_tokens']))
    scores.update(inference_time_sec=elapsed, sentences_per_sec=len(rows)/elapsed,
                  sample_count=len(rows), decode=policy, test_sha256=fingerprint('test'),
                  checkpoint_epoch=read(RESULT/name/'metadata.json')['best_epoch'],
                  unk_before=sum(r.get('unk_count', r['hyp_tokens'].count('<unk>')) for r in rows),
                  unk_after=sum(t.count('<unk>') for t in hyps))
    buckets = []
    for lo, hi, label in [(0,10,'<=10'), (11,14,'11-14'), (15,18,'15-18'), (19,9999,'>=19')]:
        group = [r for r in rows if lo <= r['src_length'] <= hi]
        buckets.append(dict(bucket=label, count=len(group),
            **bleu([r['ref_tokens'] for r in group], [r['hyp_tokens'] for r in group]),
            bertscore_f1=sum(r['bertscore_f1'] for r in group)/len(group) if group else None))
    save_json(folder/'length_buckets.json', buckets)
    with (folder/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    save_json(folder/'metrics.json', scores)
    return scores


def test():
    lock = read(OUT/'selection.json')
    if lock['weights'] != identity() or lock['val'] != fingerprint('val') or list(finalists()) != lock['finalists']:
        raise ValueError('Selection is stale. Repeat validation.')
    summary, lengths = [], []
    def record(name, mode, folder):
        scores = read(folder/'metrics.json')
        if scores['test_sha256'] != fingerprint('test'):
            raise ValueError('Test split changed')
        meta = read(RESULT/name/'metadata.json')
        summary.append(dict(model=name, mode=mode, parameters=meta['parameters']['total_trainable_params'],
                            val_bleu4=meta['best_val_bleu4'], **{k:scores.get(k) for k in
                            ('bleu1','bleu2','bleu4','rougeL','bertscore_f1','length_ratio',
                             'repetition_rate','unk_before','unk_after')}))
        lengths.extend(dict(model=name, mode=mode, **r) for r in read(folder/'length_buckets.json'))
        table(OUT/'summary.csv', summary)
        table(OUT/'length_buckets.csv', lengths)

    for name in [A, F, *NAMES]:
        model, vocab = load(name)
        if name in NAMES:
            rows, sec = predict(model, loader('test', vocab, 128), vocab, DEVICE, 50)
            report(RESULT/name, rows, sec, name, dict(strategy='greedy', max_len=50), 'greedy')
        record(name, 'greedy', RESULT/name)
        if name not in lock['policies']:
            continue
        plan = lock['policies'][name]
        best = plan['selected']
        policy = {k: best[k] for k in plan['base']}
        for copy in ([False] if name == A else [False, True]):
            mode = 'selected' if copy == best['copy'] else 'copy_ablation'
            folder = OUT/name/mode
            rows, sec = generate(model, loader('test', vocab, 32), vocab, policy, copy)
            report(folder, rows, sec, name, dict(**policy, copy=copy), mode)
            record(name, mode, folder)
        compare(RESULT/name, OUT/name/'selected', OUT/name/'paired')
        if name != A:
            off, on = ('copy_ablation','selected') if best['copy'] else ('selected','copy_ablation')
            compare(OUT/name/off, OUT/name/on, OUT/name/'paired_copy')
    g, h = lock['finalists']
    for left, right in [(A,g),(F,h),(NAMES[2],NAMES[3]),(NAMES[3],NAMES[4])]:
        compare(RESULT/left, RESULT/right, OUT/'paired_models'/f'{left}_vs_{right}')
