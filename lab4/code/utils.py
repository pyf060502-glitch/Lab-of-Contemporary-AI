"""Shared configuration, reproducibility, serialization and device helpers."""
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from dataset import ROOT


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    parent = cfg.pop('extends', None)
    if parent:
        base = load_config(path.parent / parent)
        for key, value in cfg.items():
            if key == 'model' and value.get('type', base['model']['type']) != base['model']['type']:
                base[key] = value
            elif isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        cfg = base
    if cfg['data']['src_lang'] != 'de' or cfg['data']['tgt_lang'] != 'en':
        raise ValueError('This experiment requires de -> en')
    if Path(cfg['experiment']).name != cfg['experiment']:
        raise ValueError('experiment must be a directory name')
    if cfg['experiment'] in ('', '.', '..'):
        raise ValueError('experiment must be a nonempty directory name')
    options = cfg['training']
    if options['epochs'] < 1 or options['batch_size'] < 1 or options['lr'] <= 0:
        raise ValueError('epochs, batch_size and lr must be positive')
    if options['schedule'] not in ('constant', 'cosine'):
        raise ValueError('schedule must be constant or cosine')
    if not 0 <= options['warmup_epochs'] < options['epochs']:
        raise ValueError('warmup_epochs must be nonnegative and less than epochs')
    if not all(0 <= options[k] <= 1 for k in ('teacher_forcing_start', 'teacher_forcing_end')):
        raise ValueError('teacher forcing probabilities must be between 0 and 1')
    if not 0 <= options['label_smoothing'] < 1 or options['grad_clip'] <= 0:
        raise ValueError('Invalid label smoothing or gradient clipping')
    if cfg['decode']['strategy'] != 'greedy' or cfg['decode']['max_len'] < 1:
        raise ValueError('Only greedy decoding with positive max_len is supported')
    return cfg


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def device_for(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.part')
    torch.save(payload, temporary)
    temporary.replace(path)


def restore(path, device):
    from models import build_model
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(payload['config'], payload['vocab'])
    model.load_state_dict(payload['model'])
    return model.to(device).eval(), payload
