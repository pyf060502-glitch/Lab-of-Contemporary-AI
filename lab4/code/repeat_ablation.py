"""Fixed greedy validation ablation on the frozen A checkpoint."""
import torch
import numpy as np
from bonus import A, load, RESULT
from dataset import loader, tokenize
from evaluate import words
from decoding import beam_decode
from metrics import repeat_rate
from paired_analysis import features, summary, write, KEYS


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model, vocab = load(A, 'cpu')
    inverse = {i:w for w,i in vocab['en'].items()}
    mask = torch.tensor([inverse[i].isalpha() for i in range(len(inverse))])
    batches = loader('val',vocab,64)
    rows = []
    for n in (0,3):
        for runs in (False,True):
            data = []
            for x,lens,_,indices in batches:
                ids = beam_decode(model,x,lens,no_repeat_ngram_size=n,word_mask=mask if runs else None)
                if not n and not runs:
                    assert torch.equal(ids,model.greedy_decode(x,lens))
                for idx,seq in zip(indices,ids.tolist()):
                    ref = tokenize(batches.dataset.rows[idx]['en'])
                    hyp = words(seq,inverse)
                    data.append(features(dict(ref_tokens=ref,hyp_tokens=hyp,
                        bertscore_f1=np.nan,rougeL=np.nan,repetition_rate=repeat_rate(hyp))))
            vals = np.array(data)
            stats = dict(zip(KEYS,summary(vals.sum(0))))
            rows.append(dict(trigram=bool(n),block_runs=runs,n=len(data),bleu4=stats['bleu4'],
                             length_ratio=vals[:,1].sum()/vals[:,0].sum(),
                             **{k:stats[k] for k in KEYS[3:]}))
    write(RESULT/'paired_analysis'/'validation_repetition.csv',rows)


if __name__ == '__main__':
    main()
