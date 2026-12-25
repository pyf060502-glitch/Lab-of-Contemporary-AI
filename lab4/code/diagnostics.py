"""Validation interventions and a common inference benchmark for frozen weights."""
import time
from statistics import median
import torch
from bonus import RESULT, DEVICE
from dataset import loader
from decoding import beam_decode, align
from models.custom_transformer import CustomTransformer
from models.transformer import TransformerSeq2Seq
from paired_analysis import write

DEST = RESULT / 'bonus_analysis'


def observed_forward(model, x, lens, prefix):
    if not isinstance(model, TransformerSeq2Seq):
        return model(x, lens, prefix, return_attn=True)
    # Record cross-attention from the frozen reference Transformer as a control.
    maps, handles = [], []
    def request(module, args, kwargs):
        kwargs.update(need_weights=True, average_attn_weights=False)
    def collect(module, args, output):
        maps.append(output[1])
    try:
        for block in model.transformer.decoder.layers:
            handles.append(block.multihead_attn.register_forward_pre_hook(request, with_kwargs=True))
            handles.append(block.multihead_attn.register_forward_hook(collect))
        scores = model(x, lens, prefix)
    finally:
        for handle in handles:
            handle.remove()
    return scores, maps


@torch.inference_mode()
def intervention(model, vocab, name, device, batches=None, dest=DEST):
    """Mask one source word at a fixed reference step. Pair conditions by sentence."""
    model.eval()
    batches = loader('val', vocab, 32) if batches is None else batches
    rng = torch.Generator().manual_seed(42)
    masks = {k: torch.tensor([w.isalpha() for w,i in sorted(v.items(), key=lambda z:z[1])])
             for k,v in vocab.items()}
    records, head_stats = [], []
    for x, lens, y, ids in batches:
        valid = masks['de'][x].sum(1).ge(2) & masks['en'][y[:,1:]].any(1)
        if not valid.any():
            continue
        x, lens, y = x[valid], lens[valid], y[valid]
        ids = torch.tensor(ids)[valid]
        source = masks['de'][x]
        target = masks['en'][y[:,1:]]
        # Choose the same target position across architectures, independent of attention.
        t = torch.rand(target.shape, generator=rng).masked_fill(~target,-1).argmax(1)
        random_pos = torch.rand((5,*source.shape),generator=rng).masked_fill(~source,-1).argmax(2)
        x, y, t = x.to(device), y.to(device), t.to(device)
        i = torch.arange(len(x), device=device)
        gold = y[i,t+1]
        scores, maps = observed_forward(model,x,lens,y[:,:-1])
        if isinstance(model, TransformerSeq2Seq):
            scores = model(x,lens,y[:,:-1])
        def logp(z):
            return z[i,t].log_softmax(-1)[i,gold]
        original = logp(scores)
        if isinstance(maps,list):
            for layer, prob in enumerate(maps,1):
                p = prob[i,:,t]
                ent = -(p*p.clamp_min(1e-30).log()).sum(-1)
                head_stats.append((layer, ent.cpu()))
            maps = maps[-1].mean(1)
        attention = maps[i,t].cpu()
        high = attention.masked_fill(~source,-1).argmax(1)
        low = attention.masked_fill(~source,2).argmin(1)
        positions = [high,low,*random_pos]
        drops = []
        for pos in positions:
            masked = x.clone()
            masked[i,pos.to(device)] = 3
            drops.append((original-logp(model(masked,lens,y[:,:-1]))).cpu())
        for j,idx in enumerate(ids.tolist()):
            records.append(dict(idx=idx, target_step=int(t[j]), high_pos=int(high[j]),
                low_pos=int(low[j]), high=float(drops[0][j]), low=float(drops[1][j]),
                random=float(torch.stack(drops[2:])[:,j].mean())))
    folder = dest / name
    write(folder/'occlusion.csv',records)
    write(folder/'occlusion_mean.csv',[dict(condition=k,n=len(records),
          mean_logp_drop=sum(r[k] for r in records)/len(records)) for k in ('high','low','random')])
    if head_stats:
        rows = []
        for layer in sorted(set(k for k,_ in head_stats)):
            ent = torch.cat([e for k,e in head_stats if k==layer])
            for h,v in enumerate(ent.mean(0)):
                rows.append(dict(layer=layer,head=h+1,n=len(ent),mean_entropy=float(v)))
        write(folder/'head_entropy.csv',rows)


@torch.inference_mode()
def benchmark(model,vocab,name,plan):
    """Identical resident inputs. Include alignment for copy; exclude text formatting."""
    model.eval()
    data = [(x.to(DEVICE),lens) for x,lens,_,_ in loader('test',vocab,32)]
    modes = {'greedy': lambda x,l: model.greedy_decode(x,l)}
    if isinstance(model,CustomTransformer):
        modes['uncached'] = lambda x,l: model.greedy_decode(x,l,use_kv_cache=False)
        differences = []
        for batch,(x,l) in enumerate(data):
            a,b = modes['greedy'](x,l),modes['uncached'](x,l)
            for j,(u,v) in enumerate(zip(a.tolist(),b.tolist())):
                if [i for i in u if i] != [i for i in v if i]:
                    differences.append(batch*32+j)
        write(DEST/name/'cache_check.csv',[dict(n=sum(len(x) for x,_ in data),
              mismatches=len(differences),indices=str(differences))])
        if differences:
            raise ValueError(f'{name}: cached decoding differs on {len(differences)} examples')
    if plan:
        chosen = plan['selected']
        opts = {k:chosen[k] for k in plan['base']}
        if opts.pop('block_runs',False):
            opts['word_mask'] = torch.tensor([w.isalpha() for w,i in sorted(
                vocab['en'].items(),key=lambda z:z[1])],device=DEVICE)
        def enhanced(x,l):
            ids = beam_decode(model,x,l,**opts)
            if chosen['copy']:
                align(model,x,l,ids)
            return ids
        modes['selected'] = enhanced
    rows = []
    for mode,fn in modes.items():
        for _ in range(3):
            fn(*data[0])
        times,peaks = [],[]
        for _ in range(5):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            outputs = [fn(x,l) for x,l in data]
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            peaks.append(torch.cuda.max_memory_allocated()-base)
            tokens = sum(int((ids>2).sum()) for ids in outputs)
            del outputs
        n = sum(len(x) for x,_ in data)
        rows.append(dict(model=name,mode=mode,batch_size=32,n=n,seconds=median(times),
             sentences_per_sec=n/median(times),tokens_per_sec=tokens/median(times),
             mean_length=tokens/n,peak_extra_bytes=max(peaks),raw_seconds=str(times)))
    write(DEST/name/'benchmark.csv',rows)


if __name__ == '__main__':
    from bonus import F, load
    torch.set_num_threads(4)
    model, vocab = load(F, 'cpu')
    intervention(model, vocab, F, 'cpu', dest=RESULT/'paired_analysis')
