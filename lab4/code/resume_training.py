"""Epoch snapshots for optional recovery in a fresh working directory."""
import random
import numpy as np
import torch
from utils import save_checkpoint


def save_epoch(path, metadata, model, optimizer, scheduler, train, val, history, ckpt):
    rng = np.random.get_state()
    best = torch.load(ckpt/'best.pt', map_location='cpu', weights_only=True)
    save_checkpoint(path, dict(
        metadata=metadata, best=best, history=history.read_bytes(),
        model=model.state_dict(), optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(), cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
        python=random.getstate(), numpy=(rng[0], rng[1].tolist(), *rng[2:]),
        train=train.generator.get_state(), val=val.generator.get_state()))


def restore_epoch(path, cfg, hashes, model, optimizer, scheduler, train, val, history, ckpt):
    state = torch.load(path, map_location='cpu', weights_only=True)
    best = state['best']
    if best['config'] != cfg or best['data_hashes'] != hashes:
        raise ValueError('Snapshot configuration or data changed')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    save_checkpoint(ckpt/'best.pt', best)
    history.write_bytes(state['history'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    train.generator.set_state(state['train'])
    val.generator.set_state(state['val'])
    torch.set_rng_state(state['cpu'])
    if state['gpu']:
        torch.cuda.set_rng_state_all(state['gpu'])
    return {'metadata': state['metadata']}
