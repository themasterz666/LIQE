#!/usr/bin/env python
"""Read-only Phase 9 audit of global versus content-relative MOS structure."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from content_relative_scale import (  # noqa: E402
    additive_variance_decomposition,
    algorithm_rank_stability,
    content_pair_audit,
    content_relative_transforms,
    global_content_order_conflict,
    numeric_summary,
    prediction_pair_order_consistency,
    safe_correlations,
)

OUT = ROOT / "artifacts/phase9_content_relative_scale"
DATASETS = {
    "DHQ": {
        "train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv",
        "val": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_val.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ",
    },
    "SHRQ-Regular": {
        "train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv",
        "val": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_val.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular",
    },
    "SHRQ-Aerial": {
        "train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv",
        "val": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_val.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial",
    },
    "exBeDDE": {
        "train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv",
        "val": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_val.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE",
    },
    "IVCDehazing": {
        "train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv",
        "val": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_val.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing",
    },
}
PREDICTIONS = {
    "DHQ": "outputs/phase7_cross_database/DHQ/{stage}/formal_seed20/seed_20/val_predictions_best.csv",
    "SHRQ-Regular": "outputs/formal_selection/{stage}/formal_seed20/seed_20/SHRQ-Regular/val_predictions_best.csv",
    "SHRQ-Aerial": "outputs/phase7_cross_database/SHRQ-Aerial/{stage}/formal_seed20/seed_20/val_predictions_best.csv",
    "exBeDDE": "outputs/phase7_cross_database/exBeDDE/{stage}/formal_seed20/seed_20/val_predictions_best.csv",
    "IVCDehazing": "outputs/phase7_cross_database/IVCDehazing/{stage}/formal_seed20/seed_20/val_predictions_best.csv",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha():
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
        text=True).stdout.strip()


def env_record():
    record = {"python": sys.version}
    try:
        import torch
        record.update({
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        })
        if torch.cuda.is_available():
            record["device"] = torch.cuda.get_device_name(0)
    except Exception as error:
        record["torch_error"] = repr(error)
    return record


def configure_determinism(seed=20):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def frame(path):
    result = pd.read_csv(path)
    required = {"image_path", "mos", "content_id", "algorithm_id"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    result = result.copy()
    result["content_id"] = result["content_id"].astype(str)
    result["algorithm_id"] = result["algorithm_id"].astype(str)
    result["mos"] = result["mos"].astype(float)
    return result


def split_intersection(train, val):
    return {
        "image_path": safe_set_intersection(train.image_path.astype(str), val.image_path.astype(str)),
        "content_id": safe_set_intersection(train.content_id, val.content_id),
    }


def safe_set_intersection(left, right):
    return len(set(left) & set(right))


def span_stats(transformed):
    spans = transformed.groupby("content_id")["y_global"].agg(lambda x: float(x.max() - x.min()))
    raw = transformed.groupby("content_id")["mos"].agg(lambda x: float(x.max() - x.min()))
    return {"raw": numeric_summary(raw), "global_normalized": numeric_summary(spans)}


def per_algorithm(train_t, val_t):
    result = {}
    for algorithm in sorted(set(train_t.algorithm_id) | set(val_t.algorithm_id)):
        train_group = train_t[train_t.algorithm_id == algorithm]
        val_group = val_t[val_t.algorithm_id == algorithm]
        result[algorithm] = {
            "train": {"rows": int(len(train_group)), "global_mos": numeric_summary(train_group.y_global)},
            "val": {"rows": int(len(val_group)), "global_mos": numeric_summary(val_group.y_global)},
        }
    return result


def structure_report(dataset, paths):
    train, val = frame(paths["train"]), frame(paths["val"])
    train_min, train_max = float(train.mos.min()), float(train.mos.max())
    content_means = train.groupby("content_id").mos.mean()
    algorithm_means = train.groupby("algorithm_id").mos.mean()
    train_t = content_relative_transforms(train, train_min, train_max,
                                           content_means, algorithm_means)
    val_t = content_relative_transforms(val, train_min, train_max,
                                         content_means, algorithm_means)
    all_pairs = content_pair_audit(train_t, threshold=0.05)
    thresholds = {str(threshold): content_pair_audit(train_t, threshold=threshold)
                  for threshold in (0.02, 0.05, 0.10)}
    group_sizes = train.groupby("content_id").size()
    algorithm_counts = train.groupby("content_id").algorithm_id.nunique()
    train_rank = algorithm_rank_stability(train_t)
    val_rank = algorithm_rank_stability(val_t)
    report = {
        "dataset": dataset,
        "csv": {
            "train": str(Path(paths["train"]).resolve()),
            "val": str(Path(paths["val"]).resolve()),
            "train_sha256": sha256(paths["train"]),
            "val_sha256": sha256(paths["val"]),
            "train_columns": list(train.columns),
            "val_columns": list(val.columns),
        },
        "rows": {"train": int(len(train)), "val": int(len(val))},
        "unique_contents": {"train": int(train.content_id.nunique()), "val": int(val.content_id.nunique())},
        "unique_algorithms": {"train": int(train.algorithm_id.nunique()), "val": int(val.algorithm_id.nunique())},
        "train_normalization": {"mos_min": train_min, "mos_max": train_max},
        "mos": {"train_raw": numeric_summary(train.mos), "val_raw": numeric_summary(val.mos),
                "train_global": numeric_summary(train_t.y_global), "val_global": numeric_summary(val_t.y_global)},
        "content_group_sizes": {"train": numeric_summary(group_sizes), "val": numeric_summary(val.groupby("content_id").size())},
        "algorithms_per_content": {"train": numeric_summary(algorithm_counts),
                                    "val": numeric_summary(val.groupby("content_id").algorithm_id.nunique())},
        "algorithm_counts_fixed_within_content": {
            "train": bool(algorithm_counts.nunique() <= 1),
            "val": bool(val.groupby("content_id").algorithm_id.nunique().nunique() <= 1),
        },
        "per_algorithm": per_algorithm(train_t, val_t),
        "algorithm_rank_stability": {"train": train_rank, "val": val_rank},
        "content_mos_span": {"train": span_stats(train_t), "val": span_stats(val_t)},
        "pair_audit_train": {"threshold_0.05": all_pairs, "thresholds": thresholds},
        "global_vs_content_relative_order": {
            "train": global_content_order_conflict(train_t),
            "val": global_content_order_conflict(val_t),
            "note": "within-content global order and monotonic content rank are mathematically identical; cross-content comparison is descriptive only",
        },
        "label_transform_correlations": {
            "train": {label: safe_correlations(train_t.y_global, train_t[label])
                       for label in ("y_content_rank", "y_content_minmax", "y_content_centered", "y_algorithm_centered")},
            "val": {label: safe_correlations(val_t.y_global, val_t[label])
                    for label in ("y_content_rank", "y_content_minmax", "y_content_centered", "y_algorithm_centered")},
        },
        "variance_decomposition_train": additive_variance_decomposition(train_t),
        "variance_decomposition_val": additive_variance_decomposition(val_t),
        "train_val_intersection": {
            "image_path": safe_set_intersection(train.image_path.astype(str), val.image_path.astype(str)),
            "content_id": safe_set_intersection(train.content_id, val.content_id),
        },
        "transformed_label_semantics": {
            "y_global": "train-only min/max",
            "y_content_rank": "within split content percentile rank",
            "y_content_minmax": "within split content min/max",
            "y_content_centered": "train content means only; val is undefined for disjoint contents",
            "y_algorithm_centered": "train algorithm means applied to both splits",
        },
    }
    return report, train_t, val_t


def canonical_path(value, image_root=None):
    path = Path(str(value))
    if path.is_absolute():
        return str(path.resolve())
    base = Path(image_root) if image_root is not None else ROOT
    return str((base / path).resolve())


def prediction_report(dataset, val_t, stage):
    path = ROOT / PREDICTIONS[dataset].format(stage=stage)
    pred = pd.read_csv(path)
    pred["canonical_image_path"] = pred.image_path.map(canonical_path)
    val = val_t.copy()
    val["canonical_image_path"] = val.image_path.map(
        lambda value: canonical_path(value, DATASETS[dataset]["image_root"]))
    if pred.canonical_image_path.duplicated().any():
        raise ValueError(f"duplicate prediction paths in {path}")
    merged = val.merge(pred[["canonical_image_path", "raw_mos", "prediction", "content_id", "algorithm_id"]],
                       on="canonical_image_path", how="left", suffixes=("", "_prediction"), sort=False)
    if merged.prediction.isna().any():
        raise ValueError(f"missing predictions for {dataset}/{stage}")
    prediction = merged.prediction.astype(float).to_numpy()
    normalized_prediction = (prediction - val_t.attrs.get("train_min", 0.0))
    # train min/max are attached by the caller, avoiding any val re-normalization.
    train_min, train_max = val_t.attrs["train_min"], val_t.attrs["train_max"]
    normalized_prediction = (prediction - train_min) / (train_max - train_min)
    residual_raw = prediction - merged.mos.to_numpy(dtype=float)
    residual_global = normalized_prediction - merged.y_global.to_numpy(dtype=float)
    correlations = {
        label: safe_correlations(normalized_prediction, merged[label].to_numpy(dtype=float))
        for label in ("y_global", "y_content_rank", "y_content_minmax", "y_content_centered", "y_algorithm_centered")
    }
    content_span = merged.groupby("content_id").y_global.transform(lambda x: float(x.max() - x.min()))
    residual_frame = merged.assign(prediction=prediction, normalized_prediction=normalized_prediction,
                                   residual_raw=residual_raw, residual_global=residual_global,
                                   content_span=content_span)
    quantile = pd.qcut(residual_frame.content_span.rank(method="first"), 4, labels=False, duplicates="drop")
    residual_frame["content_span_quantile"] = quantile
    def group_residual(field):
        output = {}
        for key, group in residual_frame.groupby(field, sort=True, dropna=False):
            output[str(key)] = {"rows": int(len(group)), "raw": numeric_summary(group.residual_raw),
                                "global": numeric_summary(group.residual_global)}
        return output
    return {
        "dataset": dataset, "stage": stage, "prediction_csv": str(path.resolve()), "prediction_csv_sha256": sha256(path),
        "rows": int(len(merged)),
        "order_matches_val": bool(list(merged.canonical_image_path) == list(val.canonical_image_path)),
        "raw_mos_match_count": int(np.isclose(merged.mos, merged.raw_mos, atol=1e-5).sum()),
        "correlations": correlations,
        "prediction_global": numeric_summary(normalized_prediction),
        "residual_raw": {"mean": float(np.mean(residual_raw)), "std": float(np.std(residual_raw)),
                         "mae": float(np.mean(np.abs(residual_raw))), "rmse": float(np.sqrt(np.mean(residual_raw ** 2)))},
        "residual_global": {"mean": float(np.mean(residual_global)), "std": float(np.std(residual_global)),
                             "mae": float(np.mean(np.abs(residual_global))), "rmse": float(np.sqrt(np.mean(residual_global ** 2)))},
        "residual_by_content": group_residual("content_id"),
        "residual_by_algorithm": group_residual("algorithm_id"),
        "residual_by_content_span_quantile": group_residual("content_span_quantile"),
        "prediction_order_vs_content_relative": {
            "pair_accuracy": prediction_pair_order_consistency(residual_frame, "prediction"),
            "prediction_vs_content_rank": safe_correlations(prediction, residual_frame.y_content_rank),
            "prediction_vs_content_minmax": safe_correlations(prediction, residual_frame.y_content_minmax),
        },
        "content_relative_centering": {
            "defined_rows": int(merged.y_content_centered.notna().sum()),
            "undefined_rows": int(merged.y_content_centered.isna().sum()),
        },
        "frame": residual_frame,
    }


def attach_norm(frame_report, train_min, train_max):
    # attrs are used only in-memory by prediction_report.
    frame_report.attrs["train_min"] = train_min
    frame_report.attrs["train_max"] = train_max
    return frame_report


def paired_prediction_order_agreement(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    row, column = np.triu_indices(len(left), k=1)
    left_delta = left[row] - left[column]
    right_delta = right[row] - right[column]
    valid = (left_delta != 0) & (right_delta != 0)
    agreeing = int((np.sign(left_delta[valid]) == np.sign(right_delta[valid])).sum())
    return {"comparable_pairs": int(valid.sum()), "agreeing_pairs": agreeing,
            "agreement_ratio": agreeing / int(valid.sum()) if valid.any() else None}


def standard_a1_batch_composition():
    import torch
    train = frame(DATASETS["SHRQ-Regular"]["train"])
    generator = torch.Generator().manual_seed(20)
    order = torch.randperm(len(train), generator=generator).tolist()
    contents_per_batch = []
    for start in range(0, len(order), 8):
        contents_per_batch.append(train.iloc[order[start:start + 8]].content_id.nunique())
    return {"source": "reconstructed ordinary shuffled A1 epoch 0 from fixed train row order",
            "seed": 20, "batch_size": 8, "steps": len(contents_per_batch),
            "image_presentations": len(order),
            "unique_contents_per_batch": numeric_summary(contents_per_batch)}


def pairrank_review(shrq_structure):
    result = {}
    for stage in ("p0", "c3"):
        path = ROOT / f"artifacts/phase6_pairrank/{stage}_result.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        result[stage] = {
            "result_path": str(path.resolve()), "result_sha256": sha256(path),
            "train_rank_accuracy_by_epoch": [row["train"].get("rank_accuracy") for row in payload["history"]],
            "train_valid_pair_count_by_epoch": [row["train"].get("valid_pair_count") for row in payload["history"]],
            "best_val_srocc": payload.get("best_val_raw_srocc"),
            "test_accessed": payload.get("test_accessed", False),
        }
    grouped = {}
    for name in ("p0_grouped_huber_sampler_manifest.json", "c3_pairrank_a1_sampler_manifest.json"):
        path = ROOT / "artifacts/phase6_pairrank" / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = payload["manifest"]
        grouped[name] = {
            "sha256": payload.get("manifest_sha256"),
            "epochs": manifest["epochs"], "steps_per_epoch": manifest["steps_per_epoch"],
            "image_presentations_per_epoch": manifest["image_presentations_per_epoch"],
            "batch_content_cardinality": sorted({len(set(batch["content_id"] if isinstance(batch.get("content_id"), list) else [batch.get("content_id")]))
                                                  for epoch in manifest["epoch_manifests"] for batch in epoch["batches"]}),
        }
    hashes = [value["sha256"] for value in grouped.values()]
    result["sampler"] = {"manifests": grouped, "hashes_match": len(set(hashes)) == 1}
    # The two manifests are the same deterministic content-grouped order. Standard A1 used
    # ordinary shuffled batches; the manifest records no content grouping and is not altered here.
    result["standard_a1_batch_composition"] = standard_a1_batch_composition()
    result["global_gap_content_order_review"] = shrq_structure[
        "pair_audit_train"]["threshold_0.05"]
    result["comparison_note"] = "P0/C3 grouped sampler has one content per batch; standard A1 ordinary batches mix contents while retaining 36 steps and 288 image presentations. This descriptive review cannot overturn the stopped C3 decision."
    return result


def metadata(input_files, rows):
    return {
        "git_commit": git_sha(), "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "environment": env_record(),
        "input_files": input_files, "rows": rows, "diagnostic_only": True,
        "optimizer_created": False, "scheduler_created": False, "backward_called": False,
        "val_accessed": True, "test_accessed": False, "test_paths_inspected": False,
        "test_named_files": [],
    }


def interpretation(structure, residuals):
    stable = []
    shifts = []
    evidence = {}
    for dataset, report in structure.items():
        # A 0.70 consensus-rank Spearman is a preregistered descriptive cutoff;
        # the monotonic within-content order check is intentionally not used as
        # evidence because it is tautological.
        rank_consistency = report["algorithm_rank_stability"]["train"]["content_to_consensus_spearman"]["mean"]
        content_ratio = report["variance_decomposition_train"]["content_variance_ratio"] or 0.0
        algorithm_ratio = report["variance_decomposition_train"]["algorithm_variance_ratio"] or 0.0
        stable_flag = rank_consistency is not None and rank_consistency >= 0.70
        shift_ratio = max(content_ratio, algorithm_ratio)
        stable.append(stable_flag)
        shifts.append(shift_ratio)
        evidence[dataset] = {"mean_algorithm_rank_consistency": rank_consistency,
                             "relative_stability_cutoff": 0.70,
                             "relative_stability_meets_cutoff": stable_flag,
                             "content_variance_ratio": content_ratio,
                             "algorithm_variance_ratio": algorithm_ratio,
                             "max_scale_shift_ratio": shift_ratio,
                             "scale_shift_cutoff": 0.10,
                             "scale_shift_meets_cutoff": shift_ratio >= 0.10}
    # Category is deliberately descriptive: global normalization is monotonic, so within-content
    # agreement alone is not evidence that a new scale is needed.
    if all(stable) and sum(value >= 0.10 for value in shifts) < 3:
        category = "A"
        conclusion = "Content-relative order is stable within databases; no evidence that a scale correction is the main bottleneck."
    elif sum(value >= 0.10 for value in shifts) >= 3:
        category = "B"
        conclusion = "Content-relative order is stable, while content effects are substantial in at least three databases; only a preregistered val-only scale audit could follow."
    else:
        category = "C"
        conclusion = "Content-relative labels are not uniformly stable; stop MOS/algorithm scale normalization as a method direction."
    return {"category": category, "conclusion": conclusion,
            "database_evidence": evidence,
            "stable_database_count": int(sum(stable)),
            "scale_shift_database_count": int(sum(value >= 0.10 for value in shifts)),
            "operational_notes": ["Within-content global versus rank agreement is tautological under monotonic normalization.",
                                   "Descriptive cutoffs: consensus algorithm-rank Spearman >= 0.70 for stability and max(content, algorithm) variance ratio >= 0.10 for a scale shift.",
                                   "No causal or model-selection claim is made; all prediction statistics are post-hoc diagnostics."],
            "database_content_variance_ratios": shifts}


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    configure_determinism(seed=20)
    OUT.mkdir(parents=True, exist_ok=True)
    input_paths = {}
    for dataset, paths in DATASETS.items():
        for split in ("train", "val"):
            path = paths[split]
            input_paths[f"{dataset}:{split}_csv"] = {"path": str(Path(path).resolve()), "sha256": sha256(path)}
        input_paths[f"{dataset}:image_root"] = {"path": str(Path(paths["image_root"]).resolve()),
                                                  "sha256": None,
                                                  "note": "directory path recorded, not recursively scanned"}
    for dataset, template in PREDICTIONS.items():
        for stage in ("b1", "a1"):
            path = ROOT / template.format(stage=stage)
            input_paths[f"{dataset}:{stage}_val_predictions"] = {"path": str(path.resolve()), "sha256": sha256(path)}
    for rel in ("artifacts/phase6_pairrank/p0_result.json", "artifacts/phase6_pairrank/c3_result.json",
                "artifacts/phase6_pairrank/p0_grouped_huber_sampler_manifest.json",
                "artifacts/phase6_pairrank/c3_pairrank_a1_sampler_manifest.json",
                "artifacts/phase8_prompt_domain_diagnostic/protocol_audit.json"):
        path = ROOT / rel
        input_paths[rel] = {"path": str(path.resolve()), "sha256": sha256(path)}

    structures, frames = {}, {}
    for dataset, paths in DATASETS.items():
        structures[dataset], train_t, val_t = structure_report(dataset, paths)
        val_t = attach_norm(val_t, structures[dataset]["train_normalization"]["mos_min"],
                            structures[dataset]["train_normalization"]["mos_max"])
        frames[dataset] = val_t
    rows = {dataset: report["rows"] for dataset, report in structures.items()}
    common = metadata(input_paths, rows)
    label_payload = {**common, "phase": "phase9_content_relative_scale", "datasets": structures,
                     "raw_mos_concatenated_across_datasets": False}
    write_json(OUT / "label_structure.json", label_payload)

    residuals = {}
    for dataset, val_t in frames.items():
        residuals[dataset] = {stage: prediction_report(dataset, val_t, stage) for stage in ("b1", "a1")}
        for stage in ("b1", "a1"):
            residuals[dataset][stage].pop("frame", None)
    # Pairwise A1-B1 delta versus content-relative structure, keeping per-dataset scales separate.
    for dataset, val_t in frames.items():
        b1 = prediction_report(dataset, val_t, "b1")["frame"]
        a1 = prediction_report(dataset, val_t, "a1")["frame"]
        residuals[dataset]["comparison"] = {
            "a1_minus_b1_prediction_delta": numeric_summary(a1.prediction - b1.prediction),
            "delta_vs_content_span": safe_correlations(a1.prediction - b1.prediction,
                                                         a1.groupby("content_id").y_global.transform(lambda x: x.max() - x.min())),
            "delta_vs_global_content_rank_disagreement": safe_correlations(
                a1.prediction - b1.prediction, a1.y_global - a1.y_content_rank),
            "pairwise_order_agreement_b1_a1": paired_prediction_order_agreement(
                b1.prediction, a1.prediction),
        }
    residual_payload = {**common, "phase": "phase9_prediction_residual_diagnostic", "datasets": residuals,
                        "checkpoint_selection_changed": False, "raw_mos_concatenated_across_datasets": False}
    write_json(OUT / "prediction_residuals.json", residual_payload)

    pair_payload = {**common, "phase": "phase9_pairrank_scale_review",
                    "review": pairrank_review(structures["SHRQ-Regular"]),
                    "cannot_overturn_stopped_c3": True}
    write_json(OUT / "pairrank_scale_review.json", pair_payload)
    interpretation_payload = interpretation(structures, residuals)
    protocol_payload = {**common, "phase": "phase9_content_relative_scale_protocol",
                         "scope": "fixed train/val CSVs and existing Phase 6/7/8 artifacts only",
                         "interpretation": interpretation_payload,
                         "model_forward_called": False, "optimizer_or_scheduler_called": False,
                         "backward_called": False, "split_or_checkpoint_modified": False}
    write_json(OUT / "protocol_audit.json", protocol_payload)
    lines = ["# Phase 9 Content-Relative MOS Scale Audit", "",
             "Diagnostic-only; no optimizer, scheduler, backward, training, or model forward was called.",
             "Only fixed train/val CSVs and existing Phase 6/7/8 artifacts were read; test paths were not inspected.", "",
             "| Dataset | Train rows | Val rows | Train contents | Val contents | Train alg/content | Valid pairs >=0.05 | Median normalized span | Content variance ratio |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, report in structures.items():
        lines.append(f"| {dataset} | {report['rows']['train']} | {report['rows']['val']} | {report['unique_contents']['train']} | {report['unique_contents']['val']} | {report['unique_algorithms']['train']} | {report['pair_audit_train']['threshold_0.05']['valid_pairs']} | {report['content_mos_span']['train']['global_normalized']['median']:.6f} | {report['variance_decomposition_train']['content_variance_ratio']:.6f} |")
    lines += ["", f"## Registered interpretation: Category {interpretation_payload['category']}", "", interpretation_payload["conclusion"], "",
              f"Descriptive evidence: {interpretation_payload['stable_database_count']}/5 databases meet consensus algorithm-rank Spearman >= 0.70; {interpretation_payload['scale_shift_database_count']}/5 meet max(content, algorithm) variance ratio >= 0.10.",
              "Within-content global order versus percentile rank is expected to agree because both are monotonic transforms; cross-content comparisons are descriptive only.",
              "Phase 6 P0/C3 rank metrics are reported post hoc and do not overturn the stopped C3 decision.", "",
              "No training, Full, A2/A2R, C0/C0B/C1/C2, C3/C4, grid3, multi-seed, or test inference was run."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": [str(path.resolve()) for path in sorted(OUT.iterdir())],
                      "category": interpretation_payload["category"], "test_accessed": False,
                      "test_named_files": []}, indent=2))


if __name__ == "__main__":
    main()
