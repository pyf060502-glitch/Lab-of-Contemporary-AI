"""Train one validation-controlled experiment. Never reads test samples."""
import argparse
import csv
import math
import platform
import sys
import time
import torch
import torch.nn.functional as F
import yaml
from dataset import ROOT, prepare, loader, fingerprint
from models import build_model, count_parameters
from utils import load_config, seed_all, device_for, synchronize, save_json, save_checkpoint
from evaluate import predict
from metrics import bleu


def loss_sum(logits, target, smoothing=0):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                           ignore_index=0, reduction='sum', label_smoothing=smoothing)


@torch.inference_mode()
def validation_loss(model, batches, device):
    model.eval()
    total, tokens = 0., 0
    for src, lengths, tgt, _ in batches:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, lengths, tgt[:, :-1], 1.)
        total += loss_sum(logits, tgt[:, 1:]).item()
        tokens += tgt[:, 1:].ne(0).sum().item()
    return total / tokens


def main(resume_path=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_all(cfg['seed'])
    device = device_for(args.device)
    options = cfg['training']
    vocab = prepare(cfg['data']['min_freq'])
    train = loader('train', vocab, options['batch_size'], cfg['seed'])
    val = loader('val', vocab, options['batch_size'], cfg['seed'])
    model = build_model(cfg, vocab).to(device)
    counts = count_parameters(model)
    peer_cfg = load_config(ROOT / 'code/configs' / cfg['parameter_peer'])
    peer = build_model(peer_cfg, vocab)
    peer_count = count_parameters(peer)['total_trainable_params']
    gap = abs(counts['total_trainable_params'] - peer_count) / max(peer_count, counts['total_trainable_params'])
    del peer
    if gap > .02 or not 4e6 <= counts['total_trainable_params'] <= 8e6:
        raise ValueError(f'Parameter budget failed: {counts}, peer={peer_count}, gap={gap:.4%}')
    print(f'Parameters: {counts}; peer={peer_count}; gap={gap:.4%}', flush=True)
    result = ROOT / 'result' / cfg['experiment']
    ckpt = ROOT / 'checkpoints' / cfg['experiment']
    if result.exists() and any(result.iterdir()) or ckpt.exists() and any(ckpt.iterdir()):
        raise FileExistsError('Experiment already has outputs. Choose a new experiment name.')
    result.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    (result / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    hashes = {s: fingerprint(s) for s in ('train', 'val')}
    metadata = dict(parameters=counts, peer_parameters=peer_count, parameter_relative_gap=gap,
        data_hashes=hashes, python=sys.version, torch=str(torch.__version__), platform=platform.platform(),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        seed=cfg['seed'], status='running', vocab_sizes={k: len(v) for k, v in vocab.items()},
        selection='highest validation BLEU-4, tie: lowest unsmoothed validation NLL',
        loss_definition='token-weighted unsmoothed NLL; train uses configured teacher forcing',
        training_objective='cross entropy with configured label smoothing')
    save_json(result / 'metadata.json', metadata)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'],
        betas=tuple(options['betas']), weight_decay=options['weight_decay'])
    steps = options['epochs'] * len(train)
    warmup = options['warmup_epochs'] * len(train)

    def schedule(step):
        if options['schedule'] == 'constant':
            return 1.
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1., (step - warmup) / max(1, steps - warmup))
        return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    best = (-1., -float('inf'))
    cumulative_train = cumulative_wall = 0.
    history_path = result / 'history.csv'
    first_epoch = 1
    if resume_path is not None and resume_path.exists():
        from resume_training import restore_epoch
        state = restore_epoch(resume_path, cfg, hashes, model, optimizer, scheduler,
                              train, val, history_path, ckpt)
        metadata = state['metadata']
        best = (metadata['best_val_bleu4'], -metadata['best_val_loss'])
        cumulative_train = metadata['total_train_time_sec']
        cumulative_wall = metadata['total_train_and_validation_time_sec']
        first_epoch = metadata['completed_epochs'] + 1
        print('Resumed', cfg['experiment'], 'after epoch', first_epoch - 1, flush=True)
    for epoch in range(first_epoch, options['epochs'] + 1):
        tf = options['teacher_forcing_start'] + (options['teacher_forcing_end'] - options['teacher_forcing_start']) * (epoch - 1) / max(1, options['epochs'] - 1)
        model.train()
        total_nll = total_objective = total_tokens = 0
        first_lr = optimizer.param_groups[0]['lr']
        synchronize(device)
        start = time.perf_counter()
        for src, lengths, tgt, _ in train:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(src, lengths, tgt[:, :-1], tf)
            target = tgt[:, 1:]
            tokens = target.ne(0).sum()
            objective = loss_sum(logits, target, options['label_smoothing'])
            loss = objective / tokens
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options['grad_clip'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient norm')
            optimizer.step()
            scheduler.step()
            objective_value = objective.item()
            total_nll += (loss_sum(logits.detach(), target).item()
                          if options['label_smoothing'] else objective_value)
            total_objective += objective_value
            total_tokens += tokens.item()
        synchronize(device)
        train_time = time.perf_counter() - start
        start = time.perf_counter()
        val_loss = validation_loss(model, val, device)
        predictions, _ = predict(model, val, vocab, device, cfg['decode']['max_len'])
        val_bleu = bleu([r['ref_tokens'] for r in predictions], [r['hyp_tokens'] for r in predictions])['bleu4']
        if not math.isfinite(val_loss) or not math.isfinite(val_bleu):
            raise FloatingPointError(f'Nonfinite validation metric at epoch {epoch}')
        synchronize(device)
        val_time = time.perf_counter() - start
        cumulative_train += train_time
        cumulative_wall += train_time + val_time
        row = dict(epoch=epoch, train_loss=total_nll/total_tokens,
            train_objective=total_objective/total_tokens, val_loss=val_loss,
            train_ppl=math.exp(min(80, total_nll/total_tokens)), val_ppl=math.exp(min(80, val_loss)),
            val_bleu4=val_bleu, lr=first_lr, teacher_forcing=tf,
            epoch_train_time_sec=train_time, validation_time_sec=val_time,
            cumulative_train_time_sec=cumulative_train, cumulative_wall_time_sec=cumulative_wall)
        with history_path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        key = (val_bleu, -val_loss)
        if key > best:
            best = key
            metadata.update(best_epoch=epoch, best_val_bleu4=val_bleu, best_val_loss=val_loss)
            save_checkpoint(ckpt / 'best.pt', dict(model=model.state_dict(), config=cfg,
                vocab=vocab, epoch=epoch, data_hashes=hashes, parameters=counts,
                validation={'bleu4': val_bleu, 'loss': val_loss}))
        metadata.update(completed_epochs=epoch, total_train_time_sec=cumulative_train,
            total_train_and_validation_time_sec=cumulative_wall,
            peak_gpu_memory_bytes=max(metadata.get('peak_gpu_memory_bytes', 0),
                torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0))
        save_json(result / 'metadata.json', metadata)
        if resume_path is not None:
            from resume_training import save_epoch
            save_epoch(resume_path, metadata, model, optimizer, scheduler,
                       train, val, history_path, ckpt)
        print(f'{cfg["experiment"]} epoch {epoch}: train={row["train_loss"]:.4f} val={val_loss:.4f} BLEU4={val_bleu:.2f}', flush=True)
    metadata['status'] = 'complete'
    save_json(result / 'metadata.json', metadata)


if __name__ == '__main__':
    main()
