"""Corpus BLEU (unsmoothed, percentage), mean ROUGE-L and official BERTScore."""
from collections import Counter
from dataset import detokenize


def bleu(refs, hyps):
    from nltk.translate.bleu_score import corpus_bleu
    if not refs:
        return {f'bleu{k}': None for k in (1, 2, 4)}
    return {f'bleu{k}': 100 * corpus_bleu([[r] for r in refs], hyps,
               weights=tuple([1/k] * k)) for k in (1, 2, 4)}


def sentence_score(ref, hyp):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    return 100 * sentence_bleu([ref], hyp, smoothing_function=SmoothingFunction().method1)


def repeat_rate(tokens, n=3):
    grams = list(zip(*(tokens[i:] for i in range(n))))
    return (len(grams) - len(Counter(grams))) / max(1, len(grams))


def full_metrics(refs, hyps):
    from rouge_score import rouge_scorer
    from bert_score import score
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    cands, references = list(map(detokenize, hyps)), list(map(detokenize, refs))
    # Keep the assignment's official defaults. BERTScore may download its backbone.
    _, _, f1 = score(cands, references, model_type='microsoft/deberta-large-mnli',
                     lang='en', verbose=True)
    rouge = [scorer.score(r, h)['rougeL'].fmeasure for r, h in zip(references, cands)]
    result = bleu(refs, hyps)
    result.update(rougeL=sum(rouge)/len(rouge), bertscore_f1=f1.mean().item(),
                  length_ratio=sum(map(len, hyps))/max(1, sum(map(len, refs))),
                  repetition_rate=sum(map(repeat_rate, hyps))/len(hyps))
    return result, f1.cpu().tolist(), rouge
