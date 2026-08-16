#!/usr/bin/env python
"""Read-only H0/H1 Phase 11 paired validation result and bootstrap audit."""

import hashlib
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase11_glhra"
DATASETS = ("DHQ", "SHRQ-Regular", "SHRQ-Aerial", "exBeDDE", "IVCDehazing")
VAL_ROWS = {"DHQ": 175, "SHRQ-Regular": 32, "SHRQ-Aerial": 24, "exBeDDE": 160, "IVCDehazing": 16}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha():
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def metric(target, prediction):
    target, prediction = np.asarray(target, float), np.asarray(prediction, float)
    return {
        "rows": int(len(target)), "finite": bool(np.isfinite(target).all() and np.isfinite(prediction).all()),
        "raw_srocc": float(spearmanr(target, prediction).statistic),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "mae": float(np.mean(np.abs(prediction - target))),
    }


def paired_dataset(dataset):
    root = OUT / dataset
    result = {}
    histories = {}
    frames = {}
    for stage in ("h0", "h1"):
        result_path = root / f"{stage}_result.json"
        result[stage] = json.loads(result_path.read_text())
        history = json.loads((ROOT / "outputs/phase11_glhra" / dataset / stage /
                              "formal_seed20/seed_20/history.json").read_text())
        histories[stage] = history
        frame = pd.read_csv(ROOT / "outputs/phase11_glhra" / dataset / stage /
                            "formal_seed20/seed_20/val_predictions_best.csv")
        required = {"image_path", "raw_mos", "prediction", "content_id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{dataset}/{stage} prediction columns incomplete")
        frames[stage] = frame
    left, right = frames["h0"], frames["h1"]
    columns = ["image_path", "raw_mos", "content_id"]
    if not left[columns].equals(right[columns]):
        raise ValueError(f"{dataset}: H0/H1 validation order or values differ")
    if len(left) != VAL_ROWS[dataset] or len(right) != VAL_ROWS[dataset]:
        raise ValueError(f"{dataset}: unexpected validation rows")
    norms = {}
    for stage in ("h0", "h1"):
        path = ROOT / "outputs/phase11_glhra" / dataset / stage / "formal_seed20/seed_20/normalization.json"
        norms[stage] = json.loads(path.read_text())
    if norms["h0"] != norms["h1"]:
        raise ValueError(f"{dataset}: normalization differs")
    manifest_hashes = {
        stage: result[stage]["data_order_manifest_sha256"] for stage in ("h0", "h1")}
    if len(set(manifest_hashes.values())) != 1:
        raise ValueError(f"{dataset}: data-order manifest differs")
    checkpoint_hashes = {
        stage: result[stage]["best_checkpoint_sha256"] for stage in ("h0", "h1")}
    return {
        "dataset": dataset,
        "rows": len(left),
        "contents": int(left.content_id.nunique()),
        "normalization": norms["h0"],
        "normalization_equal": True,
        "manifest_sha256": manifest_hashes["h0"],
        "manifest_equal": True,
        "h0": {
            "history": histories["h0"],
            "best_epoch": result["h0"]["best_epoch"],
            "best_val_raw_srocc": result["h0"]["best_val_raw_srocc"],
            "checkpoint": result["h0"]["best_checkpoint"],
            "checkpoint_sha256": checkpoint_hashes["h0"],
            "metrics": metric(left.raw_mos, left.prediction),
        },
        "h1": {
            "history": histories["h1"],
            "best_epoch": result["h1"]["best_epoch"],
            "best_val_raw_srocc": result["h1"]["best_val_raw_srocc"],
            "checkpoint": result["h1"]["best_checkpoint"],
            "checkpoint_sha256": checkpoint_hashes["h1"],
            "metrics": metric(right.raw_mos, right.prediction),
        },
        "h1_minus_h0": float(result["h1"]["best_val_raw_srocc"] - result["h0"]["best_val_raw_srocc"]),
        "val_pairing": {
            "image_path_equal": True, "raw_mos_equal": True, "content_id_equal": True,
            "row_order_equal": True, "prediction_values_finite": bool(
                np.isfinite(left.prediction).all() and np.isfinite(right.prediction).all()),
        },
        "test_accessed": False, "test_named_files": [],
    }


def bootstrap_one(data, rng, draws=10000):
    frame = pd.DataFrame({
        "content_id": data["_h0_frame"].content_id.astype(str),
        "raw_mos": data["_h0_frame"].raw_mos.astype(float),
        "h0": data["_h0_frame"].prediction.astype(float),
        "h1": data["_h1_frame"].prediction.astype(float),
    })
    contents = np.asarray(sorted(frame.content_id.unique()), dtype=object)
    groups = {name: np.flatnonzero(frame.content_id.to_numpy() == name) for name in contents}
    values, redraws = [], 0
    while len(values) < draws:
        sampled = rng.choice(contents, len(contents), replace=True)
        indices = np.concatenate([groups[name] for name in sampled])
        target = frame.raw_mos.to_numpy()[indices]
        if np.ptp(target) == 0:
            redraws += 1
            continue
        first = spearmanr(target, frame.h0.to_numpy()[indices]).statistic
        second = spearmanr(target, frame.h1.to_numpy()[indices]).statistic
        if not np.isfinite(first) or not np.isfinite(second):
            redraws += 1
            continue
        values.append(float(second - first))
    values = np.asarray(values)
    return {
        "draws": draws, "seed": 20, "redraw_count": redraws,
        "percentile_95_ci": [float(np.quantile(values, .025)), float(np.quantile(values, .975))],
        "mean": float(values.mean()), "median": float(np.median(values)),
    }, values


def main():
    datasets = {}
    bootstrap = {}
    arrays = []
    for dataset in DATASETS:
        data = paired_dataset(dataset)
        # Keep prediction frames local to the bootstrap function; they are not emitted.
        data["_h0_frame"] = pd.read_csv(ROOT / "outputs/phase11_glhra" / dataset / "h0/formal_seed20/seed_20/val_predictions_best.csv")
        data["_h1_frame"] = pd.read_csv(ROOT / "outputs/phase11_glhra" / dataset / "h1/formal_seed20/seed_20/val_predictions_best.csv")
        rng = np.random.default_rng(20)
        summary, values = bootstrap_one(data, rng)
        data.pop("_h0_frame"); data.pop("_h1_frame")
        datasets[dataset] = data
        bootstrap[dataset] = summary
        arrays.append(values)
    differences = [datasets[name]["h1_minus_h0"] for name in DATASETS]
    matrix = np.stack(arrays, axis=1)
    stratified = matrix.mean(axis=1)
    summary = {
        "draws": 10000, "seed": 20, "database_order": list(DATASETS),
        "positive_gain_count": int(sum(value >= .01 for value in differences)),
        "equal_weight_mean": float(np.mean(differences)),
        "equal_weight_median": float(np.median(differences)),
        "stratified_paired_bootstrap_95_ci": [float(np.quantile(stratified, .025)), float(np.quantile(stratified, .975))],
    }
    gates = {
        "at_least_3_of_5_h1_minus_h0_ge_0.01": summary["positive_gain_count"] >= 3,
        "equal_weight_median_ge_0.01": summary["equal_weight_median"] >= .01,
        "stratified_ci_lower_gt_0": summary["stratified_paired_bootstrap_95_ci"][0] > 0,
        "no_dataset_h1_minus_h0_below_minus_0.02": min(differences) >= -.02,
        "all_protocol_audits_pass": all(
            item["normalization_equal"] and item["manifest_equal"] and
            all(item["val_pairing"].values()) and not item["test_accessed"]
            for item in datasets.values()),
    }
    payload_common = {
        "git_commit": git_sha(), "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "datasets": list(DATASETS), "train_accessed": False, "val_accessed": True,
        "test_accessed": False, "test_named_files": [], "paired_val_only": True,
    }
    for dataset, data in datasets.items():
        data["git_commit"] = payload_common["git_commit"]
        data["test_accessed"] = False
        (OUT / dataset / "paired_result.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        (OUT / dataset / "paired_bootstrap.json").write_text(
            json.dumps({"dataset": dataset, "h1_minus_h0": data["h1_minus_h0"],
                        "bootstrap": bootstrap[dataset], **payload_common},
                       ensure_ascii=False, indent=2) + "\n")
    (OUT / "paired_summary.json").write_text(json.dumps(
        {**payload_common, "summary": summary, "gates": gates,
         "h1_minus_h0": {name: datasets[name]["h1_minus_h0"] for name in DATASETS}},
        ensure_ascii=False, indent=2) + "\n")
    (OUT / "paired_bootstrap.json").write_text(json.dumps(
        {**payload_common, "per_database": bootstrap, "summary": summary},
        ensure_ascii=False, indent=2) + "\n")
    lines = ["# Phase 11 GLHRA Paired Validation Results", "",
             "Read-only aggregation of completed H0/H1 val predictions. No training or test access.",
             "", "| Dataset | H0 best epoch/SROCC | H1 best epoch/SROCC | H1-H0 | Paired 95% CI |",
             "|---|---|---|---:|---|"]
    for name in DATASETS:
        item, ci = datasets[name], bootstrap[name]["percentile_95_ci"]
        lines.append(f"| {name} | {item['h0']['best_epoch']} / {item['h0']['best_val_raw_srocc']:.10f} | {item['h1']['best_epoch']} / {item['h1']['best_val_raw_srocc']:.10f} | {item['h1_minus_h0']:+.10f} | [{ci[0]:+.10f}, {ci[1]:+.10f}] |")
    lines += ["", f"Positive gains >= +0.01: {summary['positive_gain_count']}/5",
              f"Equal-weight mean: {summary['equal_weight_mean']:+.10f}",
              f"Equal-weight median: {summary['equal_weight_median']:+.10f}",
              f"Stratified paired bootstrap CI: [{summary['stratified_paired_bootstrap_95_ci'][0]:+.10f}, {summary['stratified_paired_bootstrap_95_ci'][1]:+.10f}]",
              "", "## Gates", ""]
    for name, value in gates.items():
        lines.append(f"- {name}: {value}")
    lines += ["", "Decision: stop GLHRA if any gate is false; no multi-seed, Full, C4, or test is permitted."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"completed": True, "summary": summary, "gates": gates,
                      "test_accessed": False, "test_named_files": []}, indent=2))


if __name__ == "__main__":
    main()
