"""Pure utilities for the preregistered Phase 10 frozen-CLIP Ridge probes."""

import hashlib
import json

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


RIDGE_ALPHA = 1.0
FOLD_SEED = 20
FOLD_COUNT = 5


def descriptor_arrays(view_features):
    """Build exactly the preregistered g/l_mean/l_std/l_gap/h/z arrays."""
    values = np.asarray(view_features, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != 5:
        raise ValueError("view_features must have shape [N,5,D]")
    if not np.isfinite(values).all():
        raise ValueError("view_features contain non-finite values")
    global_feature = values[:, 0]
    local = values[:, 1:]
    local_mean = local.mean(axis=1)
    local_std = local.std(axis=1, ddof=0)
    local_gap = global_feature - local_mean
    heterogeneity = np.concatenate([local_mean, local_std, local_gap], axis=1)
    combined = np.concatenate([global_feature, heterogeneity], axis=1)
    return {
        "g": global_feature,
        "l_mean": local_mean,
        "l_std": local_std,
        "l_gap": local_gap,
        "h": heterogeneity,
        "z": combined,
    }


def canonical_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=True,
        separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def deterministic_group_folds(groups, n_splits=FOLD_COUNT, seed=FOLD_SEED):
    groups = np.asarray(groups).astype(str)
    unique = np.asarray(sorted(set(groups.tolist())), dtype=object)
    if len(unique) < n_splits:
        raise ValueError("not enough unique contents for grouped folds")
    shuffled = unique[np.random.default_rng(seed).permutation(len(unique))]
    rank = {content: index for index, content in enumerate(shuffled.tolist())}
    encoded_groups = np.asarray([rank[group] for group in groups], dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    folds = []
    assigned = np.zeros(len(groups), dtype=int)
    for fold, (train_index, heldout_index) in enumerate(
            splitter.split(np.zeros((len(groups), 1)), groups=encoded_groups)):
        train_contents = sorted(set(groups[train_index]))
        heldout_contents = sorted(set(groups[heldout_index]))
        if set(train_contents) & set(heldout_contents):
            raise RuntimeError("content leaked across grouped fold")
        assigned[heldout_index] += 1
        folds.append({
            "fold": fold,
            "train_index": train_index,
            "heldout_index": heldout_index,
            "train_contents": train_contents,
            "heldout_contents": heldout_contents,
        })
    if not np.all(assigned == 1):
        raise RuntimeError("each row must occur in exactly one held-out fold")
    manifest = {
        "algorithm": "sorted contents -> seed-20 permutation -> sklearn GroupKFold on permuted integer group labels",
        "seed": int(seed), "n_splits": int(n_splits),
        "shuffled_content_order": shuffled.tolist(),
        "row_count": int(len(groups)), "unique_content_count": int(len(unique)),
        "folds": [{
            "fold": item["fold"],
            "train_rows": int(len(item["train_index"])),
            "heldout_rows": int(len(item["heldout_index"])),
            "train_contents": item["train_contents"],
            "heldout_contents": item["heldout_contents"],
        } for item in folds],
    }
    manifest["sha256"] = canonical_hash(manifest)
    return folds, manifest


def metric_record(target, prediction, include_rank=True):
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    finite = np.isfinite(target) & np.isfinite(prediction)
    target, prediction = target[finite], prediction[finite]
    result = {
        "rows": int(len(target)),
        "finite": bool(len(target) > 0 and np.isfinite(prediction).all()),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "mae": float(np.mean(np.abs(prediction - target))),
    }
    if include_rank and len(target) >= 3 and np.ptp(target) and np.ptp(prediction):
        result.update({
            "srocc": float(spearmanr(target, prediction).statistic),
            "krocc": float(kendalltau(target, prediction).statistic),
            "plcc": float(pearsonr(target, prediction).statistic),
        })
    else:
        result.update({"srocc": None, "krocc": None, "plcc": None})
    return result


def _fit_fold(train_x, heldout_x, train_y):
    scaler = StandardScaler().fit(train_x)
    ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True).fit(
        scaler.transform(train_x), train_y)
    prediction = ridge.predict(scaler.transform(heldout_x))
    audit = {
        "alpha": RIDGE_ALPHA, "fit_intercept": True,
        "scaler_fit_rows": int(len(train_x)),
        "ridge_fit_rows": int(len(train_x)),
        "coefficient_l2_norm": float(np.linalg.norm(ridge.coef_)),
        "intercept": float(ridge.intercept_),
        "coefficient_finite": bool(np.isfinite(ridge.coef_).all()),
        "intercept_finite": bool(np.isfinite(ridge.intercept_)),
        "scaler_mean_finite": bool(np.isfinite(scaler.mean_).all()),
        "scaler_scale_finite": bool(np.isfinite(scaler.scale_).all()),
        "outer_training_fold_only": True,
    }
    return prediction, audit


def content_targets(y_global, content_ids):
    y_global = np.asarray(y_global, dtype=np.float64)
    content_ids = np.asarray(content_ids).astype(str)
    content_target = np.zeros_like(y_global)
    for content in sorted(set(content_ids.tolist())):
        selected = content_ids == content
        content_target[selected] = y_global[selected].mean()
    return content_target, y_global - content_target


def run_oof_probes(descriptors, y_global, content_ids, folds):
    y_global = np.asarray(y_global, dtype=np.float64)
    content_ids = np.asarray(content_ids).astype(str)
    content_y, relative_y = content_targets(y_global, content_ids)
    names = ("q0", "q1", "content_head", "relative_head", "q2")
    predictions = {name: np.full(len(y_global), np.nan) for name in names}
    fold_audits = []
    for item in folds:
        train_index, heldout_index = item["train_index"], item["heldout_index"]
        fold = {"fold": item["fold"], "rows": int(len(heldout_index)),
                "contents": int(len(item["heldout_contents"])), "heads": {}}
        specifications = {
            "q0": (descriptors["g"], y_global),
            "q1": (descriptors["z"], y_global),
            "content_head": (descriptors["g"], content_y),
            "relative_head": (descriptors["h"], relative_y),
        }
        for name, (features, target) in specifications.items():
            prediction, audit = _fit_fold(
                features[train_index], features[heldout_index], target[train_index])
            predictions[name][heldout_index] = prediction
            fold["heads"][name] = audit
        predictions["q2"][heldout_index] = (
            predictions["content_head"][heldout_index]
            + predictions["relative_head"][heldout_index])
        for name, target in (("q0", y_global), ("q1", y_global),
                             ("q2", y_global), ("content_head", content_y),
                             ("relative_head", relative_y)):
            fold.setdefault("metrics", {})[name] = metric_record(
                target[heldout_index], predictions[name][heldout_index])
        fold_audits.append(fold)
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError("OOF predictions are incomplete or non-finite")
    metrics = {
        "q0": metric_record(y_global, predictions["q0"]),
        "q1": metric_record(y_global, predictions["q1"]),
        "q2": metric_record(y_global, predictions["q2"]),
        "content_head": metric_record(content_y, predictions["content_head"]),
        "relative_head": metric_record(relative_y, predictions["relative_head"]),
    }
    metrics["srocc_differences"] = {
        "q1_minus_q0": metrics["q1"]["srocc"] - metrics["q0"]["srocc"],
        "q2_minus_q1": metrics["q2"]["srocc"] - metrics["q1"]["srocc"],
        "q2_minus_q0": metrics["q2"]["srocc"] - metrics["q0"]["srocc"],
    }
    return {
        "targets": {"y_content": content_y, "y_relative": relative_y},
        "predictions": predictions, "metrics": metrics,
        "folds": fold_audits, "oof_assignment_complete": True,
        "descriptor_scaler_fit_scope": "outer training fold only",
        "ridge_alpha": RIDGE_ALPHA,
    }


def content_bootstrap_difference(target, q1, q2, content_ids,
                                 draws=10000, seed=20):
    target = np.asarray(target, dtype=np.float64)
    q1, q2 = np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64)
    content_ids = np.asarray(content_ids).astype(str)
    contents = np.asarray(sorted(set(content_ids.tolist())), dtype=object)
    indices = {content: np.flatnonzero(content_ids == content) for content in contents}
    rng = np.random.default_rng(seed)
    values, redraws = [], 0
    max_attempts = draws * 100
    attempts = 0
    while len(values) < draws and attempts < max_attempts:
        attempts += 1
        sampled = rng.choice(contents, size=len(contents), replace=True)
        selected = np.concatenate([indices[content] for content in sampled])
        if np.ptp(target[selected]) == 0 or np.ptp(q1[selected]) == 0 or np.ptp(q2[selected]) == 0:
            redraws += 1
            continue
        first = spearmanr(target[selected], q1[selected]).statistic
        second = spearmanr(target[selected], q2[selected]).statistic
        if not np.isfinite(first) or not np.isfinite(second):
            redraws += 1
            continue
        values.append(float(second - first))
    if len(values) != draws:
        raise RuntimeError("could not obtain requested finite bootstrap draws")
    values = np.asarray(values)
    return {
        "draws": int(draws), "seed": int(seed),
        "redraw_count": int(redraws),
        "percentile_95_ci": [float(np.quantile(values, .025)),
                             float(np.quantile(values, .975))],
        "mean": float(values.mean()), "median": float(np.median(values)),
    }, values
