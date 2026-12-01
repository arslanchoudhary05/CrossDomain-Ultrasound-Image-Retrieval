import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from basic_segmentation import configure, generate_rois, install_trainer, read_mask
from dataset_download import save_json
from methodology import ABLATIONS, BASELINES, SEEDS, loader, make_model

CLASS_NAMES = {0: 'benign', 1: 'malignant', 2: 'normal'}


def load_model(path, manifest, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    settings = checkpoint['settings']
    for name, key in [('train', 'train_ids'), ('validation', 'validation_ids')]:
        if checkpoint[key] != [r['id'] for r in manifest['retrieval'][name]]:
            raise ValueError(f'Checkpoint and {name} partition differ')
    model = make_model(settings['variant'], settings['refine_steps'], False)
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval()


@torch.inference_mode()
def embeddings(model, rows, index, device, workers):
    features, labels = [], []
    for x, y in tqdm(loader(rows, index, 16, workers), desc='Extracting embeddings', leave=False):
        vectors, _ = model(x.to(device))
        features.append(vectors.float().cpu().numpy())
        labels.append(y.numpy())
    result = np.ascontiguousarray(np.concatenate(features), dtype=np.float32)
    if not np.isfinite(result).all() or np.any(np.linalg.norm(result, axis=1) < 1e-8):
        raise ValueError('Non-finite or zero embeddings')
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result, np.concatenate(labels)


def build_index(gallery, nlist, subquantizers, bits):
    import faiss
    faiss.omp_set_num_threads(2)
    dimension = gallery.shape[1]
    if dimension % subquantizers:
        raise ValueError('Embedding dimension must divide evenly into PQ subquantizers')
    if len(gallery) < max(nlist, 2 ** bits):
        raise ValueError('Not enough reference vectors for IVF-PQ')
    quantizer = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFPQ(quantizer, dimension, nlist, subquantizers, bits, faiss.METRIC_INNER_PRODUCT)
    index.train(gallery)
    index.add(gallery)
    index.nprobe = nlist
    return index


def rank_metrics(relevance, total_relevant, ap_cutoff=None):
    relevance = np.asarray(relevance, dtype=np.int64)
    if len(relevance) < 5 or total_relevant <= 0:
        raise ValueError('At least five ranked candidates and a relevant reference are required')
    cumulative = np.cumsum(relevance)
    cutoff = len(relevance) if ap_cutoff is None else min(ap_cutoff, len(relevance))
    positions = np.arange(1, cutoff + 1)
    precision = float(cumulative[4] / 5)
    hit = float(cumulative[4] > 0)
    ap = float(np.sum(cumulative[:cutoff] / positions * relevance[:cutoff]) / total_relevant)
    mar = float(np.mean(cumulative[:5] / total_relevant))
    recall = float(cumulative[4] / total_relevant)
    if not 0 <= precision <= hit <= 1 or not 0 <= mar <= recall <= 1 or not 0 <= ap <= 1:
        raise ValueError('Invalid metric computation')
    return {'precision_at_5': precision, 'hit_rate_at_5': hit, 'average_precision': ap, 'mar_at_5': mar, 'recall_at_5': recall}


def auc_for_pairs(query_labels, gallery_labels, scores):
    relevant = (query_labels[:, None] == gallery_labels[None, :]).ravel().astype(np.uint8)
    scores = scores.ravel()
    if np.unique(relevant).size < 2:
        return None, None
    auc = float(roc_auc_score(relevant, scores))
    fpr, tpr, thresholds = roc_curve(relevant, scores)
    curve = pd.DataFrame({'fpr': fpr, 'tpr': tpr, 'threshold': thresholds})
    return auc, curve


def evaluate(index, query, q_labels, gallery, g_labels, q_rows, g_rows, destination, ap_cutoff):
    destination.mkdir(parents=True, exist_ok=True)
    distances, ranks = index.search(query, len(gallery))
    if np.any(ranks < 0) or any(len(set(row)) != len(gallery) for row in ranks):
        raise ValueError('FAISS did not return a complete unique ranking; increase nprobe')
    cosine_scores = query @ gallery.T
    records, top_records = [], []
    for i, order in enumerate(ranks):
        label = int(q_labels[i])
        relevant = g_labels[order] == label
        count = int(np.sum(g_labels == label))
        metrics = rank_metrics(relevant, count, ap_cutoff)
        records.append({'query_id': q_rows[i]['id'], 'dataset': q_rows[i]['dataset'], 'label': label, 'class': CLASS_NAMES[label], 'relevant_in_gallery': count, **metrics})
        for position, j in enumerate(order[:5], 1):
            top_records.append({'query_id': q_rows[i]['id'], 'query_image': q_rows[i]['path'], 'rank': position, 'gallery_id': g_rows[j]['id'], 'gallery_image': g_rows[j]['path'], 'gallery_label': int(g_labels[j]), 'relevant': int(g_labels[j] == label), 'ann_score': float(distances[i, position - 1]), 'cosine_similarity': float(cosine_scores[i, j])})
    frame = pd.DataFrame(records)
    frame.to_csv(destination / 'per_query_metrics.csv', index=False)
    pd.DataFrame(top_records).to_csv(destination / 'top5_retrieval.csv', index=False)
    np.savez_compressed(destination / 'rankings.npz', indices=ranks, ann_scores=distances, cosine_scores=cosine_scores, query_labels=q_labels, gallery_labels=g_labels)
    metric_cols = ['precision_at_5', 'hit_rate_at_5', 'average_precision', 'mar_at_5', 'recall_at_5']
    summaries = []
    groups = [('overall', np.ones(len(query), dtype=bool))]
    groups += [(name, q_labels == label) for label, name in CLASS_NAMES.items() if (q_labels == label).any()]
    groups += [(name, np.array([r['dataset'] == name for r in q_rows])) for name in sorted({r['dataset'] for r in q_rows})] if len({r['dataset'] for r in q_rows}) > 1 else []
    for name, selected in groups:
        values = frame.loc[selected, metric_cols].mean().to_dict()
        auc, curve = auc_for_pairs(q_labels[selected], g_labels, cosine_scores[selected])
        if curve is not None:
            curve.to_csv(destination / f'roc_{name}.csv', index=False)
        summaries.append({'group': name, 'queries': int(selected.sum()), 'precision_at_5_pct': 100 * values['precision_at_5'], 'hit_rate_at_5_pct': 100 * values['hit_rate_at_5'], 'mAP_pct': 100 * values['average_precision'], 'MAR_at_5_pct': 100 * values['mar_at_5'], 'recall_at_5_pct': 100 * values['recall_at_5'], 'auc_pairwise_cosine': auc})
    save_json(destination / 'summary.json', summaries)
    return summaries


def segmentation_evaluation(manifest, roi_index, destination):
    rows = []
    for row in manifest['segmentation']['test']:
        predicted = cv2.imread(roi_index[row['id']]['predicted_mask'], cv2.IMREAD_GRAYSCALE)
        truth = read_mask(row).astype(bool)
        if predicted is None or predicted.shape != truth.shape:
            raise ValueError(f'Invalid segmentation prediction for {row["id"]}')
        prediction = predicted > 0
        tp = int(np.count_nonzero(prediction & truth))
        tn = int(np.count_nonzero(~prediction & ~truth))
        fp = int(np.count_nonzero(prediction & ~truth))
        fn = int(np.count_nonzero(~prediction & truth))
        rows.append({'id': row['id'], 'label': row['label'], 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, **pixel_metrics(tp, tn, fp, fn)})
    frame = pd.DataFrame(rows)
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / 'per_image_segmentation.csv', index=False)
    totals = frame[['tp', 'tn', 'fp', 'fn']].sum().astype(int).to_dict()
    macro = frame[list(pixel_metrics(0, 0, 0, 0))].mean().replace({np.nan: None}).to_dict()
    save_json(destination / 'segmentation_summary.json', {'test_images': len(frame), 'micro': pixel_metrics(**totals), 'macro_excluding_undefined': macro})


def pixel_metrics(tp, tn, fp, fn):
    def ratio(a, b):
        return float(a / b) if b else None
    return {'accuracy': ratio(tp + tn, tp + tn + fp + fn), 'precision': ratio(tp, tp + fp), 'sensitivity': ratio(tp, tp + fn), 'specificity': ratio(tn, tn + fp), 'dice': ratio(2 * tp, 2 * tp + fp + fn), 'iou': ratio(tp, tp + fp + fn)}


def aggregate(records, destination):
    frame = pd.DataFrame(records)
    frame.to_csv(destination / 'all_runs.csv', index=False)
    cols = ['precision_at_5_pct', 'hit_rate_at_5_pct', 'mAP_pct', 'MAR_at_5_pct', 'recall_at_5_pct', 'auc_pairwise_cosine']
    grouped = frame.groupby(['variant', 'evaluation', 'group'], sort=False)
    summary = grouped[cols].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(destination / 'mean_sd_across_runs.csv', index=False)
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workdir', default='ultrasound_work')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--variants', nargs='+', choices=ABLATIONS + list(BASELINES), default=['full'])
    parser.add_argument('--nlist', type=int, default=16)
    parser.add_argument('--pq-subquantizers', type=int, default=16)
    parser.add_argument('--pq-bits', type=int, default=4)
    parser.add_argument('--ap-cutoff', type=int)
    args = parser.parse_args()
    if args.ap_cutoff is not None and args.ap_cutoff < 1:
        parser.error('AP cutoff must be positive')
    work = Path(args.workdir).resolve()
    manifest = json.loads((work / 'manifest.json').read_text())
    partitions = manifest['retrieval']
    gallery_rows = partitions['train']
    internal_rows = partitions['validation']
    external_rows = partitions['external']
    if {r['dataset'] for r in external_rows} != {'BUS-UCLM'} or any(r['dataset'] == 'BUS-UCLM' for r in gallery_rows + internal_rows):
        raise ValueError('Invalid cross-domain partitions')
    all_ids = [{r['id'] for r in rows} for rows in [gallery_rows, internal_rows, external_rows]]
    if any(all_ids[i] & all_ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Overlapping query and reference sets')
    for variant in args.variants:
        for seed in args.seeds:
            path = work / 'checkpoints' / variant / f'seed_{seed}' / 'final.pt'
            if not path.exists():
                raise FileNotFoundError(path)
    roi_index = json.loads((work / 'roi_index.json').read_text())
    if any(r['id'] not in roi_index for r in external_rows):
        configure(work)
        install_trainer()
        generate_rois(work, manifest, 'cuda' if args.device.startswith('cuda') else 'cpu', args.workers, ['external'])
        roi_index = json.loads((work / 'roi_index.json').read_text())
    destination = work / 'evaluation'
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / 'protocol.json', {'gallery': len(gallery_rows), 'internal_queries': len(internal_rows), 'external_queries': len(external_rows), 'top_k': 5, 'ap_cutoff': args.ap_cutoff, 'auc': 'pairwise same-class relevance versus exact cosine similarity', 'faiss': {'index': 'IVF-PQ', 'nlist': args.nlist, 'nprobe': args.nlist, 'subquantizers': args.pq_subquantizers, 'bits': args.pq_bits}, 'sd': 'sample standard deviation across independently initialized retrieval runs'})
    segmentation_evaluation(manifest, roi_index, destination / 'segmentation')
    device = torch.device(args.device)
    records = []
    import faiss
    for variant in args.variants:
        for seed in args.seeds:
            path = work / 'checkpoints' / variant / f'seed_{seed}' / 'final.pt'
            model = load_model(path, manifest, device)
            gallery, g_labels = embeddings(model, gallery_rows, roi_index, device, args.workers)
            index = build_index(gallery, args.nlist, args.pq_subquantizers, args.pq_bits)
            output = destination / variant / f'seed_{seed}'
            output.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(output / 'gallery.faiss'))
            np.savez_compressed(output / 'gallery_embeddings.npz', embeddings=gallery, labels=g_labels, ids=[r['id'] for r in gallery_rows])
            for name, rows in [('internal', internal_rows), ('external', external_rows)]:
                query, labels = embeddings(model, rows, roi_index, device, args.workers)
                summaries = evaluate(index, query, labels, gallery, g_labels, rows, gallery_rows, output / name, args.ap_cutoff)
                records.extend({'variant': variant, 'seed': seed, 'evaluation': name, **summary} for summary in summaries)
            del model
    aggregate(records, destination)


if __name__ == '__main__':
    main()
