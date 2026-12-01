import argparse
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CLASSES = {'benign': 0, 'malignant': 1, 'normal': 2}
DATASETS = {'BUSI': 'aryashah2k/breast-ultrasound-images-dataset', 'HiSBreast': 'orvile/hisbreast-breast-ultrasound-dataset', 'BUS-UCLM': 'orvile/bus-uclm-breast-ultrasound-dataset'}
EXPECTED = {'BUSI': [437, 210, 133], 'HiSBreast': [510, 462, 0], 'BUS-UCLM': [174, 90, 419]}


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')


def download_sources(work, overrides):
    roots = {}
    for name, handle in DATASETS.items():
        if overrides.get(name):
            path = Path(overrides[name]).expanduser().resolve()
        else:
            path = work / 'datasets' / name
            if not path.exists():
                import kagglehub
                downloaded = Path(kagglehub.dataset_download(handle))
                shutil.copytree(downloaded, path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        roots[name] = path
    return roots


def collect_images(root, domain):
    rows = []
    for path in sorted(root.rglob('*.png')):
        if any(re.search(r'mask|ground.?truth|annotation|overlay|label', p, re.I) for p in path.relative_to(root).parts):
            continue
        if re.search(r'\bgt\b', path.stem, re.I):
            continue
        labels = [CLASSES[p.lower()] for p in path.relative_to(root).parts[:-1] if p.lower() in CLASSES]
        if not labels:
            continue
        if len(set(labels)) != 1:
            raise ValueError(f'Ambiguous class: {path}')
        masks = []
        if domain == 'BUSI':
            masks = [str(p.resolve()) for p in sorted(path.parent.glob(path.stem + '_mask*.png'))]
            if not masks:
                raise ValueError(f'BUSI mask missing: {path}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        identifier = hashlib.sha256(f'{domain}/{path.relative_to(root)}'.encode()).hexdigest()[:24]
        rows.append(dict(id=identifier, path=str(path.resolve()), dataset=domain, label=labels[0], patient_id='', masks=masks, sha256=digest))
    counts = [sum(r['label'] == c for r in rows) for c in range(3)]
    if counts != EXPECTED[domain]:
        raise ValueError(f'{domain}: found {counts}, expected {EXPECTED[domain]}; inspect source folders or supply a class-organized dataset root')
    return rows


def key(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def patient_values(obj):
    matches = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if key(k) in {'patientid', 'patientcode', 'patientidentifier', 'patientnumber', 'patientno', 'mapatient', 'mabenhnhan', 'mabn', 'patientcodeid', 'patientidentifiercode', 'patientcodevalue'} and isinstance(v, (str, int)) and str(v).strip():
                matches.add(str(v).strip())
            elif isinstance(v, (dict, list)):
                matches.update(patient_values(v))
    elif isinstance(obj, list):
        for value in obj:
            matches.update(patient_values(value))
    return matches


def metadata_map(root, csv_path=None):
    result = defaultdict(set)
    if csv_path:
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        required = {'image', 'patient_id'}
        if not required.issubset(frame.columns):
            raise ValueError('HiSBreast metadata CSV must contain image,patient_id')
        for row in frame.to_dict('records'):
            if row['patient_id'].strip():
                result[Path(row['image']).stem].add(row['patient_id'].strip())
    else:
        for path in sorted(root.rglob('*.json')):
            try:
                obj = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError):
                continue
            ids = patient_values(obj)
            if len(ids) == 1:
                result[path.stem].update(ids)
    return result


def assign_patients(rows, mapping):
    stems = Counter(Path(r['path']).stem for r in rows)
    missing = []
    for row in rows:
        stem = Path(row['path']).stem
        values = mapping.get(stem, set())
        if len(values) != 1 or stems[stem] != 1:
            missing.append(stem)
        else:
            row['patient_id'] = next(iter(values))
    if missing:
        raise ValueError(f'Cannot verify patient IDs for {len(missing)} HiSBreast images. Supply --his-patient-csv with image,patient_id from original metadata. Examples: {missing[:10]}')


def download_his_metadata(work):
    import requests
    root = work / 'his_original'
    if root.exists():
        return root
    archive = work / 'his_original.zip'
    url = 'https://data.mendeley.com/public-api/zip/5c723rpwz2/download/1'
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with archive.open('wb') as output:
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if Path(entry.filename).is_absolute() or '..' in Path(entry.filename).parts:
                raise ValueError('Unsafe archive member')
            if entry.filename.lower().endswith('.json'):
                z.extract(entry, root)
    if not root.exists():
        raise ValueError('No JSON metadata found in HiSBreast archive')
    return root


def image_split(rows, fraction, seed):
    a, b = train_test_split(rows, test_size=fraction, random_state=seed, stratify=[r['label'] for r in rows])
    return list(a), list(b)


def group_split(rows, seed):
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['patient_id'] for r in rows])
    if len(set(groups)) < 10:
        raise ValueError('At least ten distinct patients required for group split')
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    target = np.bincount(y, minlength=3) * .1
    candidates = list(splitter.split(np.zeros(len(y)), y, groups))
    a, b = min(candidates, key=lambda pair: np.abs(np.bincount(y[pair[1]], minlength=3) - target).sum())
    if set(groups[a]) & set(groups[b]) or set(y[a]) != set(y) or set(y[b]) != set(y):
        raise ValueError('Invalid patient-stratified split')
    return [rows[i] for i in a], [rows[i] for i in b]


def assert_disjoint(partitions):
    seen = {}
    for name, rows in partitions.items():
        for row in rows:
            digest = row['sha256']
            if digest in seen and seen[digest] != name:
                raise ValueError(f'Identical image bytes across {seen[digest]} and {name}: {row["path"]}')
            seen[digest] = name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workdir', default='ultrasound_work')
    parser.add_argument('--busi-root')
    parser.add_argument('--his-root')
    parser.add_argument('--uclm-root')
    parser.add_argument('--his-metadata-root')
    parser.add_argument('--his-patient-csv')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    work = Path(args.workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    roots = download_sources(work, dict(zip(DATASETS, [args.busi_root, args.his_root, args.uclm_root])))
    busi, his, external = [collect_images(roots[name], name) for name in DATASETS]
    meta_root = Path(args.his_metadata_root) if args.his_metadata_root else roots['HiSBreast']
    mapping = metadata_map(meta_root, args.his_patient_csv)
    if not args.his_patient_csv and any(len(mapping.get(Path(r['path']).stem, set())) != 1 for r in his) and not args.his_metadata_root:
        mapping = metadata_map(download_his_metadata(work))
    assign_patients(his, mapping)
    busi_train, busi_val = image_split(busi, .1, args.seed)
    his_train, his_val = group_split(his, args.seed)
    seg_train, seg_val = image_split(busi_train, 1 / 9, args.seed)
    partitions = {'train': busi_train + his_train, 'validation': busi_val + his_val, 'external': external}
    assert_disjoint(partitions)
    segmentation = {'train': seg_train, 'validation': seg_val, 'test': busi_val}
    assert_disjoint(segmentation)
    manifest = {'seed': args.seed, 'classes': CLASSES, 'retrieval': partitions, 'segmentation': segmentation}
    save_json(work / 'manifest.json', manifest)
    summary = {name: dict(Counter(f'{r["dataset"]}:{r["label"]}' for r in rows)) for name, rows in partitions.items()}
    summary['segmentation'] = {name: len(rows) for name, rows in segmentation.items()}
    summary['his_patients'] = {'train': len({r['patient_id'] for r in his_train}), 'validation': len({r['patient_id'] for r in his_val})}
    save_json(work / 'dataset_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
