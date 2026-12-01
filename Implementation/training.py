import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import torch

from dataset_download import save_json
from methodology import ABLATIONS, BASELINES, SEEDS, RetrievalNetwork, epoch_pass, loader, make_model, set_seed


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_inputs(manifest, index):
    partitions = manifest['retrieval']
    development = {'BUSI', 'HiSBreast'}
    for name in ('train', 'validation'):
        rows = partitions[name]
        if not rows or not {r['dataset'] for r in rows}.issubset(development):
            raise ValueError(f'Invalid development partition: {name}')
        if set(r['label'] for r in rows) != {0, 1, 2}:
            raise ValueError(f'All three classes must be represented in {name}')
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate identifiers in {name}')
        for row in rows:
            if row['id'] not in index or not Path(index[row['id']]['roi']).is_file():
                raise FileNotFoundError(f'ROI missing for {row["id"]}; execute basic_segmentation.py first')
    if not partitions['external'] or {r['dataset'] for r in partitions['external']} != {'BUS-UCLM'}:
        raise ValueError('External partition must contain BUS-UCLM only')
    names = ('train', 'validation', 'external')
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            for key in ('id', 'sha256'):
                if {r[key] for r in partitions[name]} & {r[key] for r in partitions[other]}:
                    raise ValueError(f'Overlapping {key}: {name} and {other}')
    patients = []
    for name in ('train', 'validation'):
        rows = [r for r in partitions[name] if r['dataset'] == 'HiSBreast']
        if any(not r.get('patient_id') for r in rows):
            raise ValueError('HiSBreast patient identifiers are required')
        patients.append({r['patient_id'] for r in rows})
    if patients[0] & patients[1]:
        raise ValueError('HiSBreast patient overlap')
    for name in ('train', 'validation'):
        print(name, dict(Counter((r['dataset'], r['label']) for r in partitions[name])), flush=True)


def configuration(args, manifest, index, seed, variant):
    rows = manifest['retrieval']['train'] + manifest['retrieval']['validation']
    roi_signature = []
    for row in rows:
        path = Path(index[row['id']]['roi'])
        roi_signature.append([row['id'], hashlib.sha256(path.read_bytes()).hexdigest()])
    return {
        'variant': variant,
        'seed': seed,
        'refine_steps': args.refine_steps,
        'lr': args.lr,
        'finetune_lr': args.finetune_lr,
        'weight_decay': args.weight_decay,
        'margin': args.margin,
        'rotation': args.rotation,
        'pretrained_baselines': args.pretrained_baselines,
        'epochs': args.epochs,
        'finetune_epochs': args.finetune_epochs,
        'manifest_seed': manifest['seed'],
        'batch_size': 16,
        'manifest_digest': digest(manifest),
        'roi_digest': digest(roi_signature),
        'workers': args.workers
    }


def atomic_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def write_history(output, history):
    save_json(output / 'history.json', history)
    fields = ['epoch', 'phase', 'learning_rate']
    fields += [f'{part}_{metric}' for part in ('training', 'validation') for metric in ('loss', 'cross_entropy', 'triplet', 'vae', 'diffusion')]
    temp = output / 'history.csv.tmp'
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in history:
            row = {key: record[key] for key in ('epoch', 'phase', 'learning_rate')}
            for part in ('training', 'validation'):
                row.update({f'{part}_{key}': value for key, value in record[part].items()})
            writer.writerow(row)
    os.replace(temp, output / 'history.csv')


def check_metrics(metrics):
    if any(not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f'Non-finite loss: {metrics}')


def model_checkpoint(model, settings, epoch, train_ids, validation_ids):
    return {
        'model': model.state_dict(),
        'settings': settings,
        'epoch': epoch,
        'train_ids': train_ids,
        'validation_ids': validation_ids
    }


def train_one(args, manifest, index, seed, variant, device):
    settings = configuration(args, manifest, index, seed, variant)
    output = Path(args.workdir).resolve() / 'checkpoints' / variant / f'seed_{seed}'
    output.mkdir(parents=True, exist_ok=True)
    train_rows = manifest['retrieval']['train']
    validation_rows = manifest['retrieval']['validation']
    train_ids = [r['id'] for r in train_rows]
    validation_ids = [r['id'] for r in validation_rows]
    total_epochs = args.epochs + args.finetune_epochs
    resume_path = output / 'training_state.pt'
    final_path = output / 'final.pt'
    if args.resume and not resume_path.exists() and (output / 'latest.pt').exists():
        raise RuntimeError(f'No optimizer state in {output}; use a new work directory or --overwrite to restart')
    if not args.resume and not args.overwrite and any((output / name).exists() for name in ('latest.pt', 'final.pt', 'training_state.pt')):
        raise FileExistsError(f'{output} already contains checkpoints; use --resume or --overwrite')
    set_seed(seed)
    model = make_model(variant, args.refine_steps, args.pretrained_baselines and not (args.resume and resume_path.exists())).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    auxiliary = None
    if isinstance(model, RetrievalNetwork):
        auxiliary = torch.optim.AdamW(list(model.vae.parameters()) + list(model.diffusion.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    history = []
    start = 0
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location='cpu', weights_only=True)
        if state['settings'] != settings or state['train_ids'] != train_ids or state['validation_ids'] != validation_ids:
            raise ValueError('Resume configuration, source partitions or ROI contents have changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if auxiliary is not None and state['auxiliary_optimizer'] is not None:
            auxiliary.load_state_dict(state['auxiliary_optimizer'])
        history = state['history']
        start = state['epoch']
        if not 0 <= start <= total_epochs or len(history) != start:
            raise ValueError('Invalid resume history')
        print(f'Resuming {variant}, seed {seed}, completed epochs {start}/{total_epochs}', flush=True)
    elif args.overwrite:
        for name in ('latest.pt', 'final.pt', 'training_state.pt', 'history.json', 'history.csv'):
            (output / name).unlink(missing_ok=True)
    save_json(output / 'configuration.json', settings)
    print(f'{variant} | seed={seed} | device={device} | parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)
    for epoch in range(start, total_epochs):
        epoch_seed = seed * 100000 + epoch
        set_seed(epoch_seed)
        initial = epoch < args.epochs
        phase = 'representation_and_retrieval' if initial else 'metric_finetuning'
        learning_rate = args.lr if initial else args.finetune_lr
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        train_data = loader(train_rows, index, 16, args.workers, True, epoch_seed, args.rotation)
        valid_data = loader(validation_rows, index, 16, args.workers, False, epoch_seed)
        training = epoch_pass(model, train_data, optimizer, auxiliary if initial else None, device, variant, args.margin, True)
        validation = epoch_pass(model, valid_data, None, None, device, variant, args.margin, False)
        check_metrics(training)
        check_metrics(validation)
        del train_data, valid_data
        history.append({'epoch': epoch + 1, 'phase': phase, 'learning_rate': learning_rate, 'training': training, 'validation': validation})
        checkpoint = model_checkpoint(model, settings, epoch + 1, train_ids, validation_ids)
        state = dict(checkpoint, optimizer=optimizer.state_dict(), auxiliary_optimizer=auxiliary.state_dict() if auxiliary is not None else None, history=history)
        atomic_checkpoint(resume_path, state)
        atomic_checkpoint(output / 'latest.pt', checkpoint)
        write_history(output, history)
        print(f'{variant} | seed={seed} | {phase} | epoch={epoch + 1}/{total_epochs} | train={training["loss"]:.6f} | val={validation["loss"]:.6f}', flush=True)
    checkpoint = model_checkpoint(model, settings, total_epochs, train_ids, validation_ids)
    atomic_checkpoint(final_path, checkpoint)
    write_history(output, history)
    del model, optimizer, auxiliary
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'Completed: {final_path}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description='Train diffusion-enhanced ultrasound retrieval models using source-domain ROI images only')
    parser.add_argument('--workdir', default='ultrasound_work')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--variants', nargs='+', choices=ABLATIONS + list(BASELINES), default=['full'])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--finetune-epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--finetune-lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=.3)
    parser.add_argument('--rotation', type=float, default=15)
    parser.add_argument('--refine-steps', type=int, default=4)
    parser.add_argument('--pretrained-baselines', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.finetune_epochs < 0 or args.workers < 0 or not 1 <= args.refine_steps <= 1000:
        parser.error('Invalid training schedule')
    if min(args.lr, args.finetune_lr, args.margin) <= 0 or min(args.weight_decay, args.rotation) < 0:
        parser.error('Invalid optimization or augmentation parameters')
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 42949 for seed in args.seeds):
        parser.error('Seeds must be unique nonnegative integers below 42949')
    if len(set(args.variants)) != len(args.variants):
        parser.error('Variants must be unique')
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    work = Path(args.workdir).resolve()
    manifest = read_json(work / 'manifest.json')
    index = read_json(work / 'roi_index.json')
    validate_inputs(manifest, index)
    for variant in args.variants:
        for seed in args.seeds:
            train_one(args, manifest, index, seed, variant, device)


if __name__ == '__main__':
    main()
