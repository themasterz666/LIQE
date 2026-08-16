"""Pure, read-only statistics used by the Phase 8 diagnostic."""

import hashlib
import json

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

from HeteroLIQE import GENERAL_QUALITIES
from dehaze_prompts import artifacts, joint_templates, qualitys


def frozen_prompt_specification():
    return {
        'b1': {
            'type': 'general_quality_prompts',
            'quality_levels': list(GENERAL_QUALITIES),
            'effective_prompt_names': [
                f'a photo with {quality} quality'
                for quality in GENERAL_QUALITIES],
            'effective_shape': [len(GENERAL_QUALITIES)],
        },
        'a1': {
            'type': 'dehaze_quality_artifact_joint_prompts',
            'quality_levels': list(qualitys),
            'artifacts': list(artifacts),
            'templates': list(joint_templates),
            'effective_prompt_names': [
                f'{quality} | {artifact}'
                for quality in qualitys for artifact in artifacts],
            'effective_shape': [len(qualitys), len(artifacts)],
            'template_aggregation': 'arithmetic mean of two frozen text embeddings',
        },
    }


def prompt_spec_sha256():
    encoded = json.dumps(
        frozen_prompt_specification(), sort_keys=True,
        separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def train_normalization(mos):
    values = np.asarray(mos, dtype=np.float64)
    if not np.isfinite(values).all() or values.size == 0:
        raise ValueError('train MOS must be finite and non-empty')
    low, high = float(values.min()), float(values.max())
    if high <= low:
        raise ValueError('train MOS range must be positive')
    return {'mos_min': low, 'mos_max': high}


def numeric_summary(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {'count': int(len(values)), 'finite_count': 0}
    return {
        'count': int(len(values)), 'finite_count': int(len(finite)),
        'mean': float(finite.mean()), 'std': float(finite.std()),
        'min': float(finite.min()),
        'p05': float(np.quantile(finite, .05)),
        'p25': float(np.quantile(finite, .25)),
        'median': float(np.quantile(finite, .50)),
        'p75': float(np.quantile(finite, .75)),
        'p95': float(np.quantile(finite, .95)),
        'max': float(finite.max()),
    }


def safe_correlations(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {'spearman': None, 'kendall': None, 'plcc': None}
    return {
        'spearman': float(spearmanr(x, y).statistic),
        'kendall': float(kendalltau(x, y).statistic),
        'plcc': float(pearsonr(x, y).statistic),
    }


def entropy_margin(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-12, 1.0)
    entropy = -(clipped * np.log(clipped)).sum(axis=1)
    ordered = np.sort(probabilities, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return entropy, margin


def matrix_column_diagnostic(values, mos, names):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError('matrix columns and names do not align')
    if not np.isfinite(values).all():
        raise ValueError('diagnostic matrix contains non-finite values')
    rows = []
    for index, name in enumerate(names):
        rows.append({
            'index': index, 'name': name,
            'response': numeric_summary(values[:, index]),
            'mos_correlation': safe_correlations(values[:, index], mos),
        })
    return rows


def ranking_consistency(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        raise ValueError('prediction arrays must align')
    agreeing, comparable = 0, 0
    for index in range(len(left) - 1):
        left_delta = left[index] - left[index + 1:]
        right_delta = right[index] - right[index + 1:]
        valid = (left_delta != 0) & (right_delta != 0)
        comparable += int(valid.sum())
        agreeing += int(((left_delta[valid] * right_delta[valid]) > 0).sum())
    return {
        'agreeing_pairs': agreeing, 'comparable_pairs': comparable,
        'agreement_rate': agreeing / comparable if comparable else None,
        'prediction_correlation': safe_correlations(left, right),
    }


def assert_aligned(left, right):
    for field in ('image_path', 'raw_mos', 'content_id', 'algorithm_id'):
        if list(left[field]) != list(right[field]):
            raise ValueError(f'diagnostic inputs differ in {field}')
    return True
