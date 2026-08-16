#!/usr/bin/env python
"""Read-only prompt/domain diagnostic over five fixed train/val splits."""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from HeteroLIQE import MeanPromptDQA
from ImageDataset_DQA import ImageDatasetDQA, _seed_worker
from prompt_domain_diagnostic import (
    entropy_margin, frozen_prompt_specification, matrix_column_diagnostic,
    numeric_summary, prompt_spec_sha256, ranking_consistency,
    safe_correlations, train_normalization,
)
from train_hetero_dqa import environment_record, sha256, write_json


ARTIFACT_ROOT = ROOT / 'artifacts/phase8_prompt_domain_diagnostic'
DATASETS = {
    'DHQ': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ',
    },
    'SHRQ-Regular': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular',
    },
    'SHRQ-Aerial': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial',
    },
    'exBeDDE': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE',
    },
    'IVCDehazing': {
        'train': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv',
        'val': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_val.csv',
        'image_root': '/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing',
    },
}
CHECKPOINTS = {
    'DHQ': 'outputs/phase7_cross_database/DHQ/{stage}/formal_seed20/seed_20/best.pt',
    'SHRQ-Regular': 'outputs/formal_selection/{stage}/formal_seed20/seed_20/SHRQ-Regular/best.pt',
    'SHRQ-Aerial': 'outputs/phase7_cross_database/SHRQ-Aerial/{stage}/formal_seed20/seed_20/best.pt',
    'exBeDDE': 'outputs/phase7_cross_database/exBeDDE/{stage}/formal_seed20/seed_20/best.pt',
    'IVCDehazing': 'outputs/phase7_cross_database/IVCDehazing/{stage}/formal_seed20/seed_20/best.pt',
}


def git_commit():
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True,
        text=True).stdout.strip()


def file_hash(path):
    return sha256(str(path))


def image_path(row, root):
    path = Path(str(row['image_path']))
    return path if path.is_absolute() else Path(root) / path


def base_image_statistics(path):
    with Image.open(path) as source:
        width, height = source.size
        image = source.convert('RGB')
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
    luminance = (array[..., 0] * .2126 + array[..., 1] * .7152
                 + array[..., 2] * .0722)
    maximum, minimum = array.max(axis=2), array.min(axis=2)
    saturation = np.divide(
        maximum - minimum, maximum, out=np.zeros_like(maximum),
        where=maximum > 0)
    return {
        'brightness': float(luminance.mean()),
        'contrast': float(luminance.std()),
        'saturation': float(saturation.mean()),
        'width': int(width), 'height': int(height),
        'pixels': int(width * height), 'aspect_ratio': float(width / height),
    }


def group_numeric(frame, fields):
    result = {}
    for key, group in frame.groupby(fields, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        name = ' | '.join(str(value) for value in key)
        row = {'rows': int(len(group))}
        for column in ('mos', 'brightness', 'contrast', 'saturation',
                       'width', 'height', 'pixels', 'aspect_ratio'):
            if column in group:
                row[column] = numeric_summary(group[column])
        result[name] = row
    return result


def audit_dataset(dataset, paths):
    frames, split_reports = {}, {}
    train_frame = pd.read_csv(paths['train'], dtype={'content_id': str})
    normalization = train_normalization(train_frame['mos'])
    for split in ('train', 'val'):
        frame = pd.read_csv(paths[split], dtype={'content_id': str})
        frame['content_id'] = frame['content_id'].astype(str)
        frame['algorithm_id'] = frame['algorithm_id'].astype(str)
        stats = []
        for _, row in frame.iterrows():
            stats.append(base_image_statistics(image_path(row, paths['image_root'])))
        frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(stats)], axis=1)
        frame['normalized_mos'] = (
            (frame['mos'] - normalization['mos_min'])
            / (normalization['mos_max'] - normalization['mos_min']))
        spans = frame.groupby('content_id')['normalized_mos'].agg(
            lambda value: float(value.max() - value.min()))
        contents = frame.groupby('content_id')['algorithm_id'].nunique()
        split_reports[split] = {
            'csv': str(Path(paths[split]).resolve()),
            'csv_sha256': file_hash(paths[split]),
            'rows': int(len(frame)),
            'unique_contents': int(frame['content_id'].nunique()),
            'unique_algorithms': int(frame['algorithm_id'].nunique()),
            'algorithms_per_content': numeric_summary(contents),
            'mos': numeric_summary(frame['mos']),
            'normalized_content_mos_span': numeric_summary(spans),
            'image_statistics': {
                field: numeric_summary(frame[field]) for field in
                ('brightness', 'contrast', 'saturation', 'width', 'height',
                 'pixels', 'aspect_ratio')},
            'per_algorithm': group_numeric(frame, 'algorithm_id'),
            'duplicate_image_path_count': int(frame['image_path'].duplicated().sum()),
        }
        frames[split] = frame
    intersections = {
        field: len(set(frames['train'][field].astype(str))
                   & set(frames['val'][field].astype(str)))
        for field in ('image_path', 'content_id')}
    return {
        'dataset': dataset, 'image_root': str(Path(paths['image_root']).resolve()),
        'normalization': {
            **normalization, 'source': str(Path(paths['train']).resolve()),
            'val_reuses_train_normalization': True,
        },
        'splits': split_reports,
        'train_val_intersection': intersections,
        'test_accessed': False,
    }, frames


def fixed_loader(csv_path, image_root, normalization, batch_size, workers):
    dataset = ImageDatasetDQA(
        csv_path, image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=2, train=False,
        heterogeneous=False)
    generator = torch.Generator().manual_seed(20)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, worker_init_fn=_seed_worker, generator=generator,
        persistent_workers=workers > 0)


def load_model(prompt_type, checkpoint, device, trained):
    model = MeanPromptDQA(device, prompt_type, ROOT / 'weights/LIQE.pt')
    if trained:
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload['model_state_dict'], strict=True)
    model = model.to(device).float().eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def diagnostic_forward(model, images, coords, prompt_type):
    if images.ndim != 5 or coords.shape[:2] != images.shape[:2]:
        raise ValueError('fixed views and coordinates do not align')
    batch, views = images.shape[:2]
    features = model.model.encode_image(
        images.reshape(-1, *images.shape[2:])).float()
    features = F.normalize(features, dim=-1)
    scale = model.model.logit_scale.exp().float()
    if prompt_type == 'general':
        view_logits = scale * features @ model.text_features.t()
        joint_logits = view_logits.view(batch, views, -1).mean(1)
        joint_prob = F.softmax(joint_logits, dim=-1)
        quality_prob = joint_prob
        artifact_prob = None
    else:
        view_logits = scale * torch.einsum(
            'bd,qad->bqa', features, model.text_features)
        joint_logits = view_logits.view(batch, views, 5, 7).mean(1)
        joint_prob = F.softmax(joint_logits.flatten(1), dim=-1).view_as(joint_logits)
        quality_prob = joint_prob.sum(-1)
        artifact_prob = joint_prob.sum(1)
    levels = torch.linspace(0, 1, 5, device=images.device)
    quality = (quality_prob * levels).sum(1)
    embedding = F.normalize(features.view(batch, views, -1).mean(1), dim=-1)
    return {
        'quality': quality, 'joint_logits': joint_logits,
        'joint_prob': joint_prob, 'quality_prob': quality_prob,
        'artifact_prob': artifact_prob, 'embedding': embedding,
    }


def text_embedding_diagnostic(model, prompt_type):
    features = model.text_features.detach().float().cpu()
    flattened = features.reshape(-1, features.shape[-1])
    names = frozen_prompt_specification()[
        'b1' if prompt_type == 'general' else 'a1']['effective_prompt_names']
    return {
        'names': names,
        'norms': flattened.norm(dim=1).tolist(),
        'cosine_similarity': (flattened @ flattened.t()).tolist(),
        'shape': list(features.shape),
    }


def response_group(frame, quality, artifact, extra):
    result = {}
    for field in ('algorithm_id', 'content_id'):
        groups = {}
        for value, indices in frame.groupby(field, sort=True).groups.items():
            index = np.asarray(list(indices), dtype=int)
            row = {
                'rows': int(len(index)),
                'b1_prediction': numeric_summary(extra['b1_prediction'][index]),
                'a1_prediction': numeric_summary(extra['a1_prediction'][index]),
                'prediction_delta': numeric_summary(extra['delta'][index]),
                'b1_entropy': numeric_summary(extra['b1_entropy'][index]),
                'a1_entropy': numeric_summary(extra['a1_entropy'][index]),
                'b1_margin': numeric_summary(extra['b1_margin'][index]),
                'a1_margin': numeric_summary(extra['a1_margin'][index]),
                'b1_quality_probability_mean': quality['b1'][index].mean(0).tolist(),
                'a1_quality_probability_mean': quality['a1'][index].mean(0).tolist(),
                'a1_artifact_probability_mean': artifact[index].mean(0).tolist(),
            }
            groups[str(value)] = row
        result[field] = groups
    return result


def embedding_summary(embedding):
    embedding = np.asarray(embedding, dtype=np.float64)
    centroid = embedding.mean(0)
    normalized = centroid / np.linalg.norm(centroid)
    dispersion = 1.0 - embedding @ normalized
    return {
        'centroid': centroid.tolist(),
        'covariance_diagonal': embedding.var(0).tolist(),
        'global_cosine_dispersion': numeric_summary(dispersion),
    }


def split_response_diagnostic(frame, b1_output, a1_output, include_embedding):
    b1_logits = np.concatenate(b1_output['joint_logits'], axis=0).reshape(len(frame), -1)
    a1_logits = np.concatenate(a1_output['joint_logits'], axis=0).reshape(len(frame), -1)
    b1_prob = np.concatenate(b1_output['joint_prob'], axis=0).reshape(len(frame), -1)
    a1_prob = np.concatenate(a1_output['joint_prob'], axis=0).reshape(len(frame), -1)
    b1_quality = np.concatenate(b1_output['quality_prob'], axis=0)
    a1_quality = np.concatenate(a1_output['quality_prob'], axis=0)
    a1_artifact = np.concatenate(a1_output['artifact_prob'], axis=0)
    b1_prediction = np.concatenate(b1_output['quality'], axis=0)
    a1_prediction = np.concatenate(a1_output['quality'], axis=0)
    delta = a1_prediction - b1_prediction
    b1_entropy, b1_margin = entropy_margin(b1_prob)
    a1_entropy, a1_margin = entropy_margin(a1_prob)
    b1_names = frozen_prompt_specification()['b1']['effective_prompt_names']
    a1_names = frozen_prompt_specification()['a1']['effective_prompt_names']
    a1_quality_logits = a1_logits.reshape(len(frame), 5, 7).mean(2)
    a1_artifact_logits = a1_logits.reshape(len(frame), 5, 7).mean(1)
    content_span = frame.groupby('content_id')['normalized_mos'].transform(
        lambda value: value.max() - value.min()).to_numpy()
    extra = {
        'b1_prediction': b1_prediction, 'a1_prediction': a1_prediction,
        'delta': delta, 'b1_entropy': b1_entropy, 'a1_entropy': a1_entropy,
        'b1_margin': b1_margin, 'a1_margin': a1_margin,
    }
    per_image = []
    for index, row in frame.reset_index(drop=True).iterrows():
        per_image.append({
            'image_path': str(row['image_path']), 'raw_mos': float(row['mos']),
            'content_id': str(row['content_id']),
            'algorithm_id': str(row['algorithm_id']),
            'brightness': float(row['brightness']),
            'contrast': float(row['contrast']),
            'saturation': float(row['saturation']),
            'content_normalized_mos_span': float(content_span[index]),
            'b1_prediction': float(b1_prediction[index]),
            'a1_prediction': float(a1_prediction[index]),
            'a1_minus_b1_prediction': float(delta[index]),
            'b1_entropy': float(b1_entropy[index]),
            'a1_entropy': float(a1_entropy[index]),
            'b1_margin': float(b1_margin[index]),
            'a1_margin': float(a1_margin[index]),
            'b1_top_prompt': b1_names[int(b1_prob[index].argmax())],
            'a1_top_prompt': a1_names[int(a1_prob[index].argmax())],
        })
    report = {
        'rows': int(len(frame)),
        'b1': {
            'joint_logits': matrix_column_diagnostic(b1_logits, frame['mos'], b1_names),
            'quality_group_logits': matrix_column_diagnostic(
                b1_logits, frame['mos'], frozen_prompt_specification()['b1']['quality_levels']),
            'prediction': {
                'summary': numeric_summary(b1_prediction),
                'mos_correlation': safe_correlations(b1_prediction, frame['mos'])},
            'softmax_entropy': numeric_summary(b1_entropy),
            'top1_margin': numeric_summary(b1_margin),
            'top1_prompt_frequency': dict(Counter(
                b1_names[index] for index in b1_prob.argmax(1))),
        },
        'a1': {
            'joint_logits': matrix_column_diagnostic(a1_logits, frame['mos'], a1_names),
            'quality_group_logits': matrix_column_diagnostic(
                a1_quality_logits, frame['mos'], frozen_prompt_specification()['a1']['quality_levels']),
            'artifact_group_logits': matrix_column_diagnostic(
                a1_artifact_logits, frame['mos'], frozen_prompt_specification()['a1']['artifacts']),
            'prediction': {
                'summary': numeric_summary(a1_prediction),
                'mos_correlation': safe_correlations(a1_prediction, frame['mos'])},
            'softmax_entropy': numeric_summary(a1_entropy),
            'top1_margin': numeric_summary(a1_margin),
            'top1_prompt_frequency': dict(Counter(
                a1_names[index] for index in a1_prob.argmax(1))),
        },
        'comparison': {
            'prediction_delta_a1_minus_b1': numeric_summary(delta),
            'prediction_delta_correlations': {
                field: safe_correlations(delta, frame[field]) for field in
                ('brightness', 'contrast', 'saturation')},
            'content_mos_span_delta_correlation': safe_correlations(delta, content_span),
            'ranking_consistency': ranking_consistency(b1_prediction, a1_prediction),
        },
        'grouped_response': response_group(
            frame.reset_index(drop=True), {'b1': b1_quality, 'a1': a1_quality},
            a1_artifact, extra),
        'per_image': per_image,
    }
    if include_embedding:
        embeddings = np.concatenate(b1_output['embedding'], axis=0)
        report['official_image_embedding'] = embedding_summary(embeddings)
    return report


def collect_pair(models, loader, device, shared_visual=False):
    containers = {
        key: {field: [] for field in (
            'joint_logits', 'joint_prob', 'quality_prob', 'artifact_prob',
            'quality', 'embedding')}
        for key in ('b1', 'a1')}
    with torch.inference_mode():
        for batch in loader:
            images, coords = batch['I'].to(device), batch['coords'].to(device)
            b1 = diagnostic_forward(models['b1'], images, coords, 'general')
            if shared_visual:
                features = models['b1'].model.encode_image(
                    images.reshape(-1, *images.shape[2:])).float()
                features = F.normalize(features, dim=-1)
                batch_size, views = images.shape[:2]
                scale = models['b1'].model.logit_scale.exp().float()
                logits = scale * torch.einsum(
                    'bd,qad->bqa', features, models['a1'].text_features)
                logits = logits.view(batch_size, views, 5, 7).mean(1)
                prob = F.softmax(logits.flatten(1), dim=-1).view_as(logits)
                quality_prob, artifact_prob = prob.sum(-1), prob.sum(1)
                levels = torch.linspace(0, 1, 5, device=device)
                a1 = {
                    'quality': (quality_prob * levels).sum(1),
                    'joint_logits': logits, 'joint_prob': prob,
                    'quality_prob': quality_prob, 'artifact_prob': artifact_prob,
                    'embedding': F.normalize(
                        features.view(batch_size, views, -1).mean(1), dim=-1),
                }
            else:
                a1 = diagnostic_forward(models['a1'], images, coords, 'dehaze')
            for key, output in (('b1', b1), ('a1', a1)):
                for field, value in output.items():
                    if value is None:
                        continue
                    containers[key][field].append(value.detach().float().cpu().numpy())
    return containers


def input_inventory():
    files = {'official_liqe_checkpoint': str((ROOT / 'weights/LIQE.pt').resolve())}
    for dataset, paths in DATASETS.items():
        for split in ('train', 'val'):
            files[f'{dataset}:{split}_csv'] = str(Path(paths[split]).resolve())
        for stage in ('b1', 'a1'):
            files[f'{dataset}:{stage}_best_checkpoint'] = str(
                (ROOT / CHECKPOINTS[dataset].format(stage=stage)).resolve())
    for name in ('artifacts/phase2_code_data_audit.json',
                 'artifacts/phase7_cross_database/pre_audit.json',
                 'artifacts/phase7_cross_database/cross_database_summary.json'):
        files[f'frozen_audit:{name}'] = str((ROOT / name).resolve())
    return {key: {'path': value, 'sha256': file_hash(value)}
            for key, value in files.items()}


def common_metadata(args, device, data_audit):
    return {
        'git_commit': git_commit(),
        'generated_at': datetime.now(timezone.utc).astimezone().isoformat(),
        'command': shlex.join([sys.executable, *sys.argv]),
        'environment': environment_record(device),
        'input_files': input_inventory(),
        'rows': {dataset: {
            split: data_audit[dataset]['splits'][split]['rows']
            for split in ('train', 'val')} for dataset in DATASETS},
        'val_accessed': True, 'test_accessed': False,
        'test_paths_inspected': False, 'test_named_files': [],
        'diagnostic_only': True, 'optimizer_created': False,
        'scheduler_created': False, 'backward_called': False,
    }


def cosine_distance(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return float(1 - np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def build_shift(raw, data_audit):
    centroids = {
        dataset: {split: raw[dataset]['splits'][split][
            'official_image_embedding']['centroid'] for split in ('train', 'val')}
        for dataset in DATASETS}
    matrix = {}
    for split in ('train', 'val'):
        matrix[split] = {
            left: {right: cosine_distance(
                centroids[left][split], centroids[right][split])
                for right in DATASETS} for left in DATASETS}
    versus_shrq = {}
    for dataset in DATASETS:
        versus_shrq[dataset] = {}
        for split in ('train', 'val'):
            current = data_audit[dataset]['splits'][split]
            reference = data_audit['SHRQ-Regular']['splits'][split]
            response = raw[dataset]['splits'][split]['comparison'][
                'prediction_delta_a1_minus_b1']['mean']
            reference_response = raw['SHRQ-Regular']['splits'][split][
                'comparison']['prediction_delta_a1_minus_b1']['mean']
            versus_shrq[dataset][split] = {
                'embedding_centroid_cosine_distance': matrix[split][dataset]['SHRQ-Regular'],
                'brightness_mean_difference': current['image_statistics']['brightness']['mean'] - reference['image_statistics']['brightness']['mean'],
                'contrast_mean_difference': current['image_statistics']['contrast']['mean'] - reference['image_statistics']['contrast']['mean'],
                'saturation_mean_difference': current['image_statistics']['saturation']['mean'] - reference['image_statistics']['saturation']['mean'],
                'mean_prompt_prediction_delta_difference': response - reference_response,
            }
    relations, drifts = {}, {}
    for dataset in DATASETS:
        relations[dataset] = {}
        for split in ('train', 'val'):
            diagnostic = raw[dataset]['splits'][split]
            relations[dataset][split] = {
                'delta_correlations': diagnostic['comparison'][
                    'prediction_delta_correlations'],
                'content_span_delta_correlation': diagnostic['comparison'][
                    'content_mos_span_delta_correlation'],
                'per_algorithm': diagnostic['grouped_response']['algorithm_id'],
            }
        train = raw[dataset]['splits']['train']
        val = raw[dataset]['splits']['val']
        drifts[dataset] = {
            'embedding_centroid_cosine_distance': cosine_distance(
                centroids[dataset]['train'], centroids[dataset]['val']),
            'a1_minus_b1_prediction_delta_mean_val_minus_train':
                val['comparison']['prediction_delta_a1_minus_b1']['mean']
                - train['comparison']['prediction_delta_a1_minus_b1']['mean'],
            'b1_entropy_mean_val_minus_train':
                val['b1']['softmax_entropy']['mean'] - train['b1']['softmax_entropy']['mean'],
            'a1_entropy_mean_val_minus_train':
                val['a1']['softmax_entropy']['mean'] - train['a1']['softmax_entropy']['mean'],
        }
    return {
        'embedding_centroid_cosine_distance_matrix': matrix,
        'differences_versus_shrq_regular': versus_shrq,
        'prompt_response_relations': relations,
        'train_to_val_drift': drifts,
    }


def interpretation(raw, trained, shift):
    phase7 = json.loads((ROOT / 'artifacts/phase7_cross_database/'
                         'cross_database_summary.json').read_text())
    phase7_diff = {row['dataset']: row['a1_minus_b1']
                   for row in phase7['new_database_results']}
    phase7_diff['SHRQ-Regular'] = phase7[
        'frozen_shrq_regular_reference']['a1_minus_b1']
    official_direction, trained_direction = {}, {}
    for dataset in DATASETS:
        official = raw[dataset]['splits']['val']
        fitted = trained[dataset]['splits']['val']
        official_effect = (
            official['a1']['prediction']['mos_correlation']['spearman']
            - official['b1']['prediction']['mos_correlation']['spearman'])
        fitted_effect = (
            fitted['a1']['prediction']['mos_correlation']['spearman']
            - fitted['b1']['prediction']['mos_correlation']['spearman'])
        official_direction[dataset] = official_effect
        trained_direction[dataset] = fitted_effect
    ivc_rows = raw['IVCDehazing']['splits']['val']['rows']
    return {
        'dhq_negative_gain': {
            'evidence': 'supported_as_association_not_causation',
            'phase7_a1_minus_b1': phase7_diff['DHQ'],
            'official_prompt_srocc_difference': official_direction['DHQ'],
            'trained_prompt_srocc_difference': trained_direction['DHQ'],
            'note': 'Use grouped-response and entropy/margin fields to identify associated algorithms; no causal claim.',
        },
        'shrq_aerial_positive_gain': {
            'evidence': 'association_only',
            'phase7_a1_minus_b1': phase7_diff['SHRQ-Aerial'],
            'official_prompt_srocc_difference': official_direction['SHRQ-Aerial'],
            'embedding_distance_to_shrq_regular_val': shift[
                'differences_versus_shrq_regular']['SHRQ-Aerial']['val'][
                    'embedding_centroid_cosine_distance'],
        },
        'exbedde_near_zero_gain': {
            'evidence': 'consistent_with_similar_prompt_response_after_fitting',
            'phase7_a1_minus_b1': phase7_diff['exBeDDE'],
            'official_prompt_srocc_difference': official_direction['exBeDDE'],
            'trained_prompt_srocc_difference': trained_direction['exBeDDE'],
            'train_rows': raw['exBeDDE']['splits']['train']['rows'],
        },
        'ivc_uncertainty': {
            'evidence': 'small_validation_sample_is_a_primary_precision_limit',
            'val_rows': ivc_rows,
            'phase7_a1_minus_b1': phase7_diff['IVCDehazing'],
            'phase7_ci': next(row['paired_bootstrap_95_ci'] for row in
                              phase7['new_database_results']
                              if row['dataset'] == 'IVCDehazing'),
        },
        'official_vs_trained_direction': {
            dataset: {
                'official_srocc_difference': official_direction[dataset],
                'trained_srocc_difference': trained_direction[dataset],
                'same_direction': bool(
                    np.sign(official_direction[dataset])
                    == np.sign(trained_direction[dataset])),
            } for dataset in DATASETS},
        'next_direction_evidence': {
            'dataset_conditioned_prompt_calibration': 'insufficient; would require preregistered validation experiment',
            'prompt_mixture_or_gating': 'insufficient; current correlations do not validate learned selection',
            'mos_algorithm_scale_normalization': 'supported_for_read_only_follow-up because scales and algorithm structures differ strongly',
            'clip_feature_domain_alignment': 'insufficient until embedding shifts are linked reproducibly to performance',
            'stop_prompt_branch': 'supported as the default given Phase 7 gate failure; retain SHRQ-Regular domain baseline only',
        },
    }


def summary_markdown(data_audit, raw, trained, shift, explanations):
    lines = [
        '# Phase 8 Prompt and Domain Diagnostic', '',
        'Diagnostic only: inference_mode=true, optimizer=false, backward=false, scheduler=false.',
        'Only fixed train/validation splits were read; no test path was inspected.', '',
        '## Dataset overview', '',
        '| Dataset | Train | Val | Train MOS min/max | Contents train/val | Algorithms train/val |',
        '|---|---:|---:|---|---|---|',
    ]
    for dataset, audit in data_audit.items():
        train, val = audit['splits']['train'], audit['splits']['val']
        lines.append(
            f"| {dataset} | {train['rows']} | {val['rows']} | "
            f"{audit['normalization']['mos_min']:.6g}/{audit['normalization']['mos_max']:.6g} | "
            f"{train['unique_contents']}/{val['unique_contents']} | "
            f"{train['unique_algorithms']}/{val['unique_algorithms']} |")
    lines.extend(['', '## Val prompt effects', '',
                  '| Dataset | Official A1-B1 SROCC | Trained A1-B1 SROCC | Official delta mean | Trained delta mean |',
                  '|---|---:|---:|---:|---:|'])
    for dataset in DATASETS:
        raw_val, trained_val = raw[dataset]['splits']['val'], trained[dataset]['splits']['val']
        raw_s = raw_val['a1']['prediction']['mos_correlation']['spearman'] - raw_val['b1']['prediction']['mos_correlation']['spearman']
        train_s = trained_val['a1']['prediction']['mos_correlation']['spearman'] - trained_val['b1']['prediction']['mos_correlation']['spearman']
        lines.append(
            f"| {dataset} | {raw_s:+.6f} | {train_s:+.6f} | "
            f"{raw_val['comparison']['prediction_delta_a1_minus_b1']['mean']:+.6f} | "
            f"{trained_val['comparison']['prediction_delta_a1_minus_b1']['mean']:+.6f} |")
    lines.extend(['', '## Interpretation', '',
                  '- DHQ: associated prompt response/entropy/algorithm patterns are descriptive, not causal.',
                  '- SHRQ-Aerial: the positive Phase 7 result is not sufficient evidence for a general prompt mechanism.',
                  '- exBeDDE: the near-zero fitted difference persists despite its larger training set.',
                  '- IVCDehazing: 16 validation rows are a primary source of its wide uncertainty interval.',
                  '- Next step: retain A1 only as the SHRQ-Regular domain baseline; prioritize read-only MOS/algorithm-scale semantics before any preregistered new method.',
                  '', 'No training, test inference, Full, C4, grid3, or multi-seed run was performed.', ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Read-only Phase 8 prompt/domain diagnostic; train/val only.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise RuntimeError('CUDA is required for the full read-only diagnostic')
    device = torch.device(args.device)
    torch.manual_seed(20)
    torch.cuda.manual_seed_all(20)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    data_audit, frames = {}, {}
    for dataset, paths in DATASETS.items():
        data_audit[dataset], frames[dataset] = audit_dataset(dataset, paths)
    common = common_metadata(args, device, data_audit)
    protocol = {
        **common, 'phase': 'phase8_prompt_domain_diagnostic',
        'scope': 'five fixed train/validation splits and frozen checkpoints',
        'prompt_specification': frozen_prompt_specification(),
        'prompt_specification_sha256': prompt_spec_sha256(),
        'data_audit': data_audit,
        'fixed_views': 'global plus ordered grid-2 local crops; train=False for both splits',
        'inference_context': 'torch.inference_mode',
        'model_or_prompt_modified': False,
        'raw_mos_concatenated_across_datasets': False,
    }
    write_json(ARTIFACT_ROOT / 'protocol_audit.json', protocol)

    raw = {}
    raw_models = {
        'b1': load_model('general', ROOT / 'weights/LIQE.pt', device, False),
        'a1': load_model('dehaze', ROOT / 'weights/LIQE.pt', device, False),
    }
    raw_text = {
        'b1': text_embedding_diagnostic(raw_models['b1'], 'general'),
        'a1': text_embedding_diagnostic(raw_models['a1'], 'dehaze'),
    }
    for dataset, paths in DATASETS.items():
        raw[dataset] = {'splits': {}}
        normalization = data_audit[dataset]['normalization']
        for split in ('train', 'val'):
            loader = fixed_loader(
                paths[split], paths['image_root'], normalization,
                args.batch_size, args.num_workers)
            output = collect_pair(raw_models, loader, device, shared_visual=True)
            raw[dataset]['splits'][split] = split_response_diagnostic(
                frames[dataset][split], output['b1'], output['a1'], True)
    raw_report = {
        **common, 'phase': 'phase8_raw_official_prompt_semantics',
        'checkpoint': common['input_files']['official_liqe_checkpoint'],
        'text_embeddings': raw_text, 'datasets': raw,
        'interpretation_limit': 'correlation and response statistics are not performance or causal evidence',
    }
    write_json(ARTIFACT_ROOT / 'raw_prompt_diagnostic.json', raw_report)
    del raw_models
    torch.cuda.empty_cache()

    trained = {}
    for dataset, paths in DATASETS.items():
        models = {}
        for stage, prompt_type in (('b1', 'general'), ('a1', 'dehaze')):
            checkpoint = ROOT / CHECKPOINTS[dataset].format(stage=stage)
            models[stage] = load_model(prompt_type, checkpoint, device, True)
        trained[dataset] = {
            'checkpoint_sha256': {
                stage: file_hash(ROOT / CHECKPOINTS[dataset].format(stage=stage))
                for stage in ('b1', 'a1')},
            'text_embeddings': {
                'b1': text_embedding_diagnostic(models['b1'], 'general'),
                'a1': text_embedding_diagnostic(models['a1'], 'dehaze')},
            'splits': {},
        }
        normalization = data_audit[dataset]['normalization']
        for split in ('train', 'val'):
            loader = fixed_loader(
                paths[split], paths['image_root'], normalization,
                args.batch_size, args.num_workers)
            output = collect_pair(models, loader, device, shared_visual=False)
            trained[dataset]['splits'][split] = split_response_diagnostic(
                frames[dataset][split], output['b1'], output['a1'], False)
        del models
        torch.cuda.empty_cache()
    trained_report = {
        **common, 'phase': 'phase8_trained_checkpoint_prompt_plus_fit',
        'datasets': trained,
        'distinction': 'Each B1/A1 best checkpoint includes prompt semantics plus dataset-specific visual fine-tuning.',
    }
    write_json(ARTIFACT_ROOT / 'trained_checkpoint_diagnostic.json', trained_report)

    shift = build_shift(raw, data_audit)
    explanations = interpretation(raw, trained, shift)
    shift_report = {
        **common, 'phase': 'phase8_dataset_shift_diagnostic',
        'dataset_shift': shift, 'preregistered_questions': explanations,
        'raw_mos_concatenated_across_datasets': False,
    }
    write_json(ARTIFACT_ROOT / 'dataset_shift_diagnostic.json', shift_report)
    (ARTIFACT_ROOT / 'SUMMARY.md').write_text(
        summary_markdown(data_audit, raw, trained, shift, explanations),
        encoding='utf-8')
    print(json.dumps({
        'completed': True, 'diagnostic_only': True,
        'optimizer_created': False, 'backward_called': False,
        'scheduler_created': False, 'val_accessed': True,
        'test_accessed': False, 'test_named_files': [],
        'outputs': [str(path) for path in sorted(ARTIFACT_ROOT.iterdir())],
    }, indent=2))


if __name__ == '__main__':
    main()
