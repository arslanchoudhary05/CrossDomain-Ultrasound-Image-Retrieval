import argparse
import importlib.util
import json
import os
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from dataset_download import save_json

DATASET_NAME = 'Dataset501_BUSI'
TRAINER = 'nnUNetTrainerBUSI15'


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f'Cannot read {path}')
    return image


def read_mask(row):
    shape = read_gray(row['path']).shape
    result = np.zeros(shape, dtype=np.uint8)
    for path in row['masks']:
        mask = read_gray(path)
        if mask.shape != shape:
            raise ValueError(f'Mask dimensions differ: {path}')
        result |= (mask > 0).astype(np.uint8)
    return result


def write_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot write {path}')


def configure(work):
    for name, folder in [('nnUNet_raw', 'nnunet_raw'), ('nnUNet_preprocessed', 'nnunet_preprocessed'), ('nnUNet_results', 'nnunet_results')]:
        path = work / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)


def install_trainer():
    spec = importlib.util.find_spec('nnunetv2')
    if spec is None:
        raise ImportError('Install nnunetv2 before segmentation')
    path = Path(spec.origin).parent / 'training' / 'nnUNetTrainer' / (TRAINER + '.py')
    source = 'import torch\nfrom nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\nclass nnUNetTrainerBUSI15(nnUNetTrainer):\n    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device(\'cuda\')):\n        super().__init__(plans, configuration, fold, dataset_json, device)\n        self.num_epochs = 15\n'
    if path.exists() and path.read_text() != source:
        raise RuntimeError(f'Existing custom trainer differs: {path}')
    path.write_text(source)


def prepare(work, manifest):
    raw = Path(os.environ['nnUNet_raw']) / DATASET_NAME
    splits = manifest['segmentation']
    for row in tqdm(splits['train'] + splits['validation'], desc='BUSI nnU-Net preparation'):
        case = row['id']
        write_png(raw / 'imagesTr' / f'{case}_0000.png', read_gray(row['path']))
        write_png(raw / 'labelsTr' / f'{case}.png', read_mask(row))
    save_json(raw / 'dataset.json', {'channel_names': {'0': 'grayscale'}, 'labels': {'background': 0, 'lesion': 1}, 'numTraining': len(splits['train']) + len(splits['validation']), 'file_ending': '.png', 'overwrite_image_reader_writer': 'NaturalImage2DIO'})
    return [{'train': [r['id'] for r in splits['train']], 'val': [r['id'] for r in splits['validation']]}]


def run(command):
    print(' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True)


def train(work, manifest, device, workers):
    splits = prepare(work, manifest)
    install_trainer()
    run(['nnUNetv2_plan_and_preprocess', '-d', '501', '-c', '2d', '-np', str(workers), '--verify_dataset_integrity'])
    save_json(Path(os.environ['nnUNet_preprocessed']) / DATASET_NAME / 'splits_final.json', splits)
    os.environ['nnUNet_n_proc_DA'] = str(workers)
    run(['nnUNetv2_train', '501', '2d', '0', '-tr', TRAINER, '-device', device])


def predict_partition(work, rows, name, device, workers):
    input_dir = work / 'segmentation_inputs' / name
    output_dir = work / 'segmentation_predictions' / name
    output_dir.mkdir(parents=True, exist_ok=True)
    for row in tqdm(rows, desc=f'Preparing {name}'):
        write_png(input_dir / f'{row["id"]}_0000.png', read_gray(row['path']))
    run(['nnUNetv2_predict', '-i', input_dir, '-o', output_dir, '-d', '501', '-c', '2d', '-f', '0', '-tr', TRAINER, '-chk', 'checkpoint_final.pth', '-device', device, '-npp', workers, '-nps', workers])
    return output_dir


def crop_prediction(image, prediction):
    if image.shape != prediction.shape:
        raise ValueError('Predicted mask does not match source image')
    ys, xs = np.nonzero(prediction > 0)
    if len(xs):
        bounds = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        bounds = [0, 0, image.shape[1], image.shape[0]]
    x1, y1, x2, y2 = bounds
    roi = cv2.resize(image[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)
    return roi, bounds, not len(xs)


def generate_rois(work, manifest, device, workers, names):
    index_path = work / 'roi_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for name in names:
        rows = manifest['retrieval'][name]
        output = predict_partition(work, rows, name, device, workers)
        for row in tqdm(rows, desc=f'ROI extraction {name}'):
            predicted_path = output / f'{row["id"]}.png'
            roi, bounds, fallback = crop_prediction(read_gray(row['path']), read_gray(predicted_path))
            destination = work / 'roi' / name / f'{row["id"]}.png'
            write_png(destination, roi)
            index[row['id']] = {'roi': str(destination), 'predicted_mask': str(predicted_path), 'bbox_xyxy_exclusive': bounds, 'empty_prediction': fallback}
        save_json(index_path, index)
    print(f'ROI index: {index_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workdir', default='ultrasound_work')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--external-only', action='store_true')
    args = parser.parse_args()
    work = Path(args.workdir).resolve()
    manifest = json.loads((work / 'manifest.json').read_text())
    configure(work)
    random.seed(manifest['seed'])
    np.random.seed(manifest['seed'])
    install_trainer()
    if not args.predict_only and not args.external_only:
        train(work, manifest, args.device, args.workers)
    names = ['external'] if args.external_only else ['train', 'validation']
    generate_rois(work, manifest, args.device, args.workers, names)


if __name__ == '__main__':
    main()
