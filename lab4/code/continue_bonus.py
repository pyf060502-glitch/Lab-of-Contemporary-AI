"""Run bonus experiments with persistent, verified per-run archives."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from bonus import (ROOT, RESULT, PATHS, SEEDS, A, F, build_model, training_vocab,
                   load_config, load, read)


def archive(path, files):
    tmp = path.with_suffix('.partial')
    with ZipFile(tmp, 'w', ZIP_DEFLATED, compresslevel=1) as z:
        for f in files:
            if f.is_file():
                z.write(f, f.relative_to(ROOT))
    with ZipFile(tmp) as z:
        if z.testzip():
            raise IOError(path)
    tmp.replace(path)
    print('Saved', path.name, path.stat().st_size, flush=True)


def recover(path, prefixes):
    with ZipFile(path) as z:
        if any(not n.startswith(prefixes) or '..' in Path(n).parts or '\\' in n
               for n in z.namelist()):
            raise ValueError(path)
        z.extractall(ROOT)


def train_group(path, store):
    import train
    from plot_results import plot_run
    cfg = load_config(path)
    name = cfg['experiment']
    folder = RESULT/name
    ckpt = ROOT/'checkpoints'/name
    done = store/(name+'.zip')
    if done.exists():
        recover(done, (f'result/{name}/', f'checkpoints/{name}/'))
        load(name, 'cpu')
        print('Verified', name, flush=True)
        return
    with (patch.object(train, 'build_model', build_model),
          patch.object(train, 'prepare', training_vocab),
          patch.object(sys, 'argv', ['train.py','--config',str(path),'--device','cuda'])):
        train.main(store/(name+'.pt'))
    load(name, 'cpu')
    plot_run(folder)
    archive(done, [*folder.rglob('*'), ckpt/'best.pt'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('store', type=Path)
    store = parser.parse_args().store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA-enabled GPU is required to resume training.')
    if shutil.disk_usage(store).free < 3 * 1024**3:
        raise RuntimeError('3 GiB of free space recommended for snapshots and archives')
    from check_bonus import check
    check()
    for path in PATHS + SEEDS:
        train_group(path, store)
    for stage in ('select', 'test', 'analyze', 'summarize'):
        done = store/(stage+'.zip')
        if done.exists():
            recover(done, ('result/bonus_', *(f"result/{load_config(p)['experiment']}/" for p in PATHS)))
            continue
        print('Starting', stage, flush=True)
        args = ['code/summarize_bonus.py'] if stage == 'summarize' else ['code/bonus.py',stage]
        subprocess.run([sys.executable, '-u', *args], check=True)
        files = [f for d in RESULT.glob('bonus_*') for f in d.rglob('*')]
        if stage == 'test':
            for p in PATHS:
                folder = RESULT/load_config(p)['experiment']
                if read(folder/'metrics.json')['sample_count'] != 1000:
                    raise ValueError(folder)
                files.extend(folder.glob('*.json*'))
        archive(done, files)
    files = [f for base in (RESULT, ROOT/'checkpoints') for d in base.iterdir()
             if d.name not in (A,F,'transformer_base_seed42','_private') for f in d.rglob('*')]
    archive(store/'bonus_results.zip', files)
    print('SHA256', hashlib.sha256((store/'bonus_results.zip').read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
