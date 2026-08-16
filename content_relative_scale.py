"""Pure statistics for the Phase 9 content-relative MOS audit."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def numeric_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'count': 0, 'mean': None, 'std': None, 'min': None,
                'p05': None, 'p25': None, 'median': None,
                'p75': None, 'p95': None, 'max': None}
    return {
        'count': int(len(values)), 'mean': float(values.mean()),
        'std': float(values.std()), 'min': float(values.min()),
        'p05': float(np.quantile(values, .05)),
        'p25': float(np.quantile(values, .25)),
        'median': float(np.quantile(values, .5)),
        'p75': float(np.quantile(values, .75)),
        'p95': float(np.quantile(values, .95)),
        'max': float(values.max()),
    }


def safe_correlations(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    left, right = left[mask], right[mask]
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return {'rows': int(len(left)), 'spearman': None,
                'kendall': None, 'plcc': None}
    return {
        'rows': int(len(left)),
        'spearman': float(spearmanr(left, right).statistic),
        'kendall': float(kendalltau(left, right).statistic),
        'plcc': float(pearsonr(left, right).statistic),
    }


def _percentile_rank(values):
    values = pd.Series(values)
    if len(values) == 1:
        return pd.Series([.5], index=values.index)
    ranks = values.rank(method='average') - 1.0
    return ranks / (len(values) - 1.0)


def content_relative_transforms(frame, train_min, train_max,
                                train_content_means=None,
                                train_algorithm_means=None):
    """Return a copy; every content transform is group-local."""
    result = frame.copy(deep=True)
    result['y_global'] = (
        (result['mos'] - train_min) / (train_max - train_min))
    result['y_content_rank'] = result.groupby(
        'content_id', sort=False)['mos'].transform(_percentile_rank)
    group_min = result.groupby('content_id')['mos'].transform('min')
    group_max = result.groupby('content_id')['mos'].transform('max')
    span = group_max - group_min
    result['y_content_minmax'] = np.where(
        span > 0, (result['mos'] - group_min) / span, .5)
    if train_content_means is None:
        train_content_means = result.groupby('content_id')['mos'].mean()
    result['y_content_centered'] = (
        result['mos'] - result['content_id'].map(train_content_means))
    if train_algorithm_means is None:
        train_algorithm_means = result.groupby('algorithm_id')['mos'].mean()
    result['y_algorithm_centered'] = (
        result['mos'] - result['algorithm_id'].map(train_algorithm_means))
    return result


def content_pair_audit(frame, threshold=.05):
    total = ties = low_non_tie = valid = consistent = 0
    gap_values, rank_gap_values = [], []
    for _, group in frame.groupby('content_id', sort=True):
        global_values = group['y_global'].to_numpy(dtype=float)
        rank_values = group['y_content_rank'].to_numpy(dtype=float)
        for left in range(len(group) - 1):
            global_delta = global_values[left] - global_values[left + 1:]
            rank_delta = rank_values[left] - rank_values[left + 1:]
            for gd, rd in zip(global_delta, rank_delta):
                total += 1
                gap = abs(float(gd))
                if gap == 0:
                    ties += 1
                elif gap < threshold:
                    low_non_tie += 1
                else:
                    valid += 1
                    gap_values.append(gap)
                    rank_gap_values.append(abs(float(rd)))
                    consistent += int(np.sign(gd) == np.sign(rd))
    return {
        'threshold': threshold, 'all_unordered_pairs': total,
        'ties': ties, 'ties_ratio': ties / total if total else None,
        'low_gap_non_tie_pairs': low_non_tie,
        'low_gap_non_tie_ratio': low_non_tie / total if total else None,
        'valid_pairs': valid, 'valid_pair_ratio': valid / total if total else None,
        'valid_pair_global_content_order_consistency':
            consistent / valid if valid else None,
        'valid_pair_global_gap': numeric_summary(gap_values),
        'valid_pair_content_rank_gap': numeric_summary(rank_gap_values),
        'valid_pair_gap_relation': safe_correlations(
            gap_values, rank_gap_values),
    }


def global_content_order_conflict(frame):
    global_values = frame['y_global'].to_numpy(dtype=float)
    rank_values = frame['y_content_rank'].to_numpy(dtype=float)
    content = frame['content_id'].astype(str).to_numpy()
    result = {}
    for label, include_same in (
            ('within_content', True), ('cross_content_descriptive', False)):
        comparable = conflicts = 0
        for left in range(len(frame) - 1):
            same = content[left] == content[left + 1:]
            selected = same if include_same else ~same
            gd = global_values[left] - global_values[left + 1:]
            rd = rank_values[left] - rank_values[left + 1:]
            valid = selected & (gd != 0) & (rd != 0)
            comparable += int(valid.sum())
            conflicts += int(((gd[valid] * rd[valid]) < 0).sum())
        result[label] = {
            'comparable_pairs': comparable, 'conflicts': conflicts,
            'conflict_ratio': conflicts / comparable if comparable else None,
        }
    return result


def additive_variance_decomposition(frame):
    values = frame['y_global'].to_numpy(dtype=float)
    grand = float(values.mean())
    content_mean = frame.groupby('content_id')['y_global'].mean()
    algorithm_mean = frame.groupby('algorithm_id')['y_global'].mean()
    content_counts = frame.groupby('content_id').size()
    algorithm_counts = frame.groupby('algorithm_id').size()
    content_effect = frame['content_id'].map(content_mean) - grand
    algorithm_effect = frame['algorithm_id'].map(algorithm_mean) - grand
    fitted = grand + content_effect + algorithm_effect
    total = float(np.square(values - grand).sum())
    content_ss = float(sum(
        content_counts[key] * (value - grand) ** 2
        for key, value in content_mean.items()))
    algorithm_ss = float(sum(
        algorithm_counts[key] * (value - grand) ** 2
        for key, value in algorithm_mean.items()))
    residual_ss = float(np.square(values - fitted.to_numpy()).sum())
    balanced = (
        content_counts.nunique() == 1
        and frame.groupby('content_id')['algorithm_id'].nunique().nunique() == 1)
    return {
        'descriptive_only': True, 'balanced_content_algorithm_table': bool(balanced),
        'total_sum_squares': total,
        'content_sum_squares': content_ss,
        'algorithm_sum_squares': algorithm_ss,
        'residual_sum_squares': residual_ss,
        'content_variance_ratio': content_ss / total if total else None,
        'algorithm_variance_ratio': algorithm_ss / total if total else None,
        'residual_variance_ratio': residual_ss / total if total else None,
        'additive_explained_ratio':
            (content_ss + algorithm_ss) / total if total else None,
    }


def algorithm_rank_stability(frame):
    rank = frame.pivot(index='content_id', columns='algorithm_id',
                       values='y_content_rank')
    consensus = rank.mean(axis=0)
    content_correlations = []
    for _, row in rank.iterrows():
        valid = row.notna() & consensus.notna()
        correlation = safe_correlations(
            row[valid].to_numpy(), consensus[valid].to_numpy())['spearman']
        if correlation is not None:
            content_correlations.append(correlation)
    per_algorithm = {
        str(column): {
            'content_count': int(rank[column].notna().sum()),
            'rank_mean': float(rank[column].mean()),
            'rank_std': float(rank[column].std(ddof=0)),
        } for column in rank.columns}
    return {
        'per_algorithm': per_algorithm,
        'content_to_consensus_spearman': numeric_summary(content_correlations),
        'algorithm_rank_std_across_content': numeric_summary([
            value['rank_std'] for value in per_algorithm.values()]),
    }


def prediction_pair_order_consistency(frame, prediction_column):
    comparable = correct = 0
    for _, group in frame.groupby('content_id', sort=True):
        target = group['mos'].to_numpy(dtype=float)
        prediction = group[prediction_column].to_numpy(dtype=float)
        for left in range(len(group) - 1):
            td = target[left] - target[left + 1:]
            pd = prediction[left] - prediction[left + 1:]
            valid = (td != 0) & (pd != 0)
            comparable += int(valid.sum())
            correct += int(((td[valid] * pd[valid]) > 0).sum())
    return {
        'comparable_pairs': comparable, 'correct_pairs': correct,
        'accuracy': correct / comparable if comparable else None,
    }
