"""Final test evaluation. Run only after validation-based model selection."""
import argparse
import json
import time
import torch
from dataset import ROOT, loader, tokenize, detokenize, fingerprint
from utils import restore, device_for, synchronize, save_json
from metrics import bleu, full_metrics, sentence_score, repeat_rate


def words(ids, inverse):
    result = []
    for idx in ids:
        if idx == 2:
            break
        if idx not in (0, 1):
            result.append(inverse[idx])
    return result


@torch.inference_mode()
def predict(model, batches, vocab, device, max_len):
    inverse = {v: k for k, v in vocab['en'].items()}
    model.eval()
    result = []
    synchronize(device)
    start = time.perf_counter()
    for src, lengths, _, ids in batches:
        outputs = model.greedy_decode(src.to(device), lengths, max_len).cpu().tolist()
        for idx, output in zip(ids, outputs):
            row = batches.dataset.rows[idx]
            result.append({'idx': idx, 'src': row['de'], 'ref': row['en'],
                           'src_length': len(tokenize(row['de'])),
                           'ref_tokens': tokenize(row['en']),
                           'hyp_tokens': words(output, inverse)})
    synchronize(device)
    return sorted(result, key=lambda r: r['idx']), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = device_for(args.device)
    model, state = restore(args.checkpoint, device)
    cfg, vocab = state['config'], state['vocab']
    for split, expected in state['data_hashes'].items():
        if fingerprint(split) != expected:
            raise ValueError(f'{split} changed since training')
    rows, elapsed = predict(model, loader('test', vocab, cfg['training']['batch_size']),
                            vocab, device, cfg['decode']['max_len'])
    refs, hyps = [r['ref_tokens'] for r in rows], [r['hyp_tokens'] for r in rows]
    # Release translation weights before loading the larger BERTScore backbone.
    del model
    scores, f1, rouge = full_metrics(refs, hyps)
    for r, b, g in zip(rows, f1, rouge):
        r.update(hyp=detokenize(r['hyp_tokens']), bertscore_f1=b, rougeL=g,
                 sentence_bleu4=sentence_score(r['ref_tokens'], r['hyp_tokens']),
                 repetition_rate=repeat_rate(r['hyp_tokens']))
    buckets = []
    for low, high, label in [(0, 10, '<=10'), (11, 14, '11-14'),
                             (15, 18, '15-18'), (19, float('inf'), '>=19')]:
        subset = [r for r in rows if low <= r['src_length'] <= high]
        buckets.append(dict(bucket=label, count=len(subset),
            **bleu([r['ref_tokens'] for r in subset], [r['hyp_tokens'] for r in subset]),
            bertscore_f1=sum(r['bertscore_f1'] for r in subset)/len(subset) if subset else None))
    scores.update(inference_time_sec=elapsed, sentences_per_sec=len(rows)/elapsed,
                  sample_count=len(rows), decode=cfg['decode'], test_sha256=fingerprint('test'),
                  checkpoint_epoch=state['epoch'], bleu_scale='0-100', other_metric_scale='0-1',
                  bertscore_model='microsoft/deberta-large-mnli',
                  inference_scope='data loading, transfer, greedy decode and CPU collection; excludes metrics')
    folder = ROOT / 'result' / cfg['experiment']
    save_json(folder / 'metrics.json', scores)
    save_json(folder / 'length_buckets.json', buckets)
    (folder / 'predictions.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+'\n', encoding='utf-8')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
