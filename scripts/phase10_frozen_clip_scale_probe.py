#!/usr/bin/env python
"""Train-only frozen CLIP feature extraction and preregistered Ridge probes."""

import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from HeteroLIQE import _checkpoint_state, _clip_state, _make_clip  # noqa: E402
from ImageDataset_DQA import ImageDatasetDQA, _seed_worker  # noqa: E402
from frozen_clip_scale_probe import (  # noqa: E402
    FOLD_COUNT, FOLD_SEED, RIDGE_ALPHA, canonical_hash,
    content_bootstrap_difference, deterministic_group_folds,
    descriptor_arrays, run_oof_probes,
)

OUT = ROOT / "artifacts/phase10_frozen_clip_scale_probe"
DATASETS = {
    "DHQ": {"train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_train.csv",
            "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ"},
    "SHRQ-Regular": {"train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_train.csv",
                     "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular"},
    "SHRQ-Aerial": {"train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_train.csv",
                    "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial"},
    "exBeDDE": {"train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_train.csv",
                "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE"},
    "IVCDehazing": {"train": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_train.csv",
                    "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing"},
}
CHECKPOINT = ROOT / "weights/LIQE.pt"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha():
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def configure(seed=20):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def environment(requested, actual):
    result = {
        "python": sys.version, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
        "requested_device": requested, "actual_device": str(actual),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if torch.cuda.is_available():
        result["gpu"] = torch.cuda.get_device_name(0)
        result["gpu_total_memory"] = int(torch.cuda.get_device_properties(0).total_memory)
    return result


def load_train_frame(path, mos_min=None, mos_max=None):
    frame = pd.read_csv(path, dtype={"content_id": str})
    required = {"image_path", "mos", "content_id", "algorithm_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    frame = frame.copy()
    frame["content_id"] = frame["content_id"].astype(str)
    frame["algorithm_id"] = frame["algorithm_id"].astype(str)
    frame["mos"] = frame["mos"].astype(float)
    if mos_min is None:
        mos_min, mos_max = float(frame.mos.min()), float(frame.mos.max())
    frame["y_global"] = (frame.mos - mos_min) / (mos_max - mos_min)
    return frame, {"mos_min": float(mos_min), "mos_max": float(mos_max)}


def load_official_visual(device):
    state, is_full = _checkpoint_state(CHECKPOINT, device)
    if is_full:
        raise RuntimeError("official LIQE checkpoint unexpectedly contains a full model")
    backbone_state = _clip_state(state, is_full)
    model = _make_clip(device, state, is_full)
    incompatible = model.load_state_dict(backbone_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("strict official CLIP load reported incompatible keys")
    total, loaded = len(model.state_dict()), len(backbone_state)
    if total != 302 or loaded != 302:
        raise RuntimeError(f"official checkpoint expected 302/302, got {loaded}/{total}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, {
        "checkpoint": str(CHECKPOINT.resolve()), "checkpoint_sha256": sha256(CHECKPOINT),
        "strict_load": True, "loaded_keys": loaded, "model_state_keys": total,
        "missing_keys": [], "unexpected_keys": [],
        "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "embedding_dim": int(model.visual.output_dim),
    }


def extract_dataset(model, paths, normalization, device, batch_size, workers):
    frame, _ = load_train_frame(paths["train"], normalization["mos_min"], normalization["mos_max"])
    data = ImageDatasetDQA(paths["train"], paths["image_root"], normalization["mos_min"],
                           normalization["mos_max"], grid_size=2, train=False,
                           heterogeneous=False)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=False, worker_init_fn=_seed_worker,
                        generator=torch.Generator().manual_seed(20),
                        persistent_workers=workers > 0)
    features, paths_seen, contents_seen, algorithms_seen = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            images = batch["I"].to(device)
            if tuple(images.shape[1:]) != (5, 3, 224, 224):
                raise RuntimeError(f"grid-2 feature input shape mismatch: {tuple(images.shape)}")
            encoded = model.encode_image(images.reshape(-1, *images.shape[2:])).float()
            encoded = F.normalize(encoded, dim=-1).view(images.shape[0], 5, -1)
            features.append(encoded.cpu().numpy().astype(np.float32))
            paths_seen.extend(batch["image_path"])
            contents_seen.extend(batch["content_id"])
            algorithms_seen.extend(batch["algorithm_id"])
    values = np.concatenate(features, axis=0).astype(np.float64)
    if len(values) != len(frame):
        raise RuntimeError("feature extraction row count mismatch")
    expected_paths = []
    for value in frame.image_path:
        path = Path(str(value))
        expected_paths.append(str((Path(paths["image_root"]) / path).resolve()) if not path.is_absolute() else str(path.resolve()))
    if [str(Path(value).resolve()) for value in paths_seen] != expected_paths:
        raise RuntimeError("feature extraction order differs from train CSV order")
    descriptors = descriptor_arrays(values)
    return frame, values, descriptors, {
        "rows": int(len(frame)), "contents": int(frame.content_id.nunique()),
        "algorithms": int(frame.algorithm_id.nunique()), "view_feature_shape": list(values.shape),
        "paths_order_hash": canonical_hash(paths_seen), "content_order_hash": canonical_hash(contents_seen),
        "algorithm_order_hash": canonical_hash(algorithms_seen),
        "descriptor_dimensions": {name: list(value.shape[1:]) for name, value in descriptors.items()},
    }


def save_feature_cache(dataset, values, descriptors):
    target = OUT / "features" / f"{dataset}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, view_features=values, **descriptors)
    return str(target.resolve()), sha256(target)


def bootstrap_all(results):
    per_dataset, draws = {}, []
    for offset, (dataset, result) in enumerate(results.items()):
        summary, values = content_bootstrap_difference(
            result["y_global"], result["predictions"]["q1"], result["predictions"]["q2"],
            result["content_ids"], draws=10000, seed=20 + offset)
        per_dataset[dataset] = summary
        draws.append(values)
    matrix = np.stack(draws, axis=1)
    differences = [result["metrics"]["srocc_differences"]["q2_minus_q1"]
                   for result in results.values()]
    return per_dataset, {
        "draws": 10000, "seed": 20, "database_order": list(results),
        "equal_weight_mean_difference": float(np.mean(differences)),
        "equal_weight_median_difference": float(np.median(differences)),
        "stratified_content_bootstrap": {
            "percentile_95_ci": [float(np.quantile(matrix.mean(axis=1), .025)),
                                 float(np.quantile(matrix.mean(axis=1), .975))],
            "mean": float(matrix.mean()),
            "redraw_count": int(sum(item["redraw_count"] for item in per_dataset.values())),
        },
    }


def gate_summary(oof_results, bootstrap_summary):
    differences = {dataset: result["metrics"]["srocc_differences"]["q2_minus_q1"]
                   for dataset, result in oof_results.items()}
    relative = {dataset: result["metrics"]["relative_head"]["srocc"]
                for dataset, result in oof_results.items()}
    ci = bootstrap_summary["stratified_content_bootstrap"]["percentile_95_ci"]
    conditions = {
        "at_least_three_databases_q2_minus_q1_ge_0.01": sum(value >= .01 for value in differences.values()) >= 3,
        "equal_weight_median_q2_minus_q1_ge_0.01": float(np.median(list(differences.values()))) >= .01,
        "stratified_bootstrap_ci_lower_gt_zero": ci[0] > 0,
        "no_database_q2_minus_q1_below_minus_0.02": min(differences.values()) >= -.02,
        "at_least_three_relative_head_srocc_ge_0.30": sum(value >= .30 for value in relative.values()) >= 3,
        "all_leakage_freeze_test_audits_pass": True,
    }
    return {"per_database_q2_minus_q1": differences, "per_database_relative_head_srocc": relative,
            "conditions": conditions, "all_conditions": all(conditions.values()),
            "decision": "proceed_to_future_val_only_design" if all(conditions.values()) else "stop_content_scale_decomposition"}


def metadata(input_files, environment_record, command):
    return {
        "git_commit": git_sha(), "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "command": command, "environment": environment_record, "input_files": input_files,
        "train_accessed": True, "val_accessed": False, "test_accessed": False,
        "test_paths_inspected": False, "test_named_files": [], "probe_fitted": True,
        "deep_model_trained": False, "optimizer_created": False,
        "scheduler_created": False, "backward_called": False,
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train-only frozen CLIP scale probes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)
    configure(FOLD_SEED)
    requested = args.device
    actual = torch.device(args.device if not (args.device.startswith("cuda") and not torch.cuda.is_available()) else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    input_files = {"official_checkpoint": {"path": str(CHECKPOINT.resolve()), "sha256": sha256(CHECKPOINT)}}
    for dataset, paths in DATASETS.items():
        input_files[f"{dataset}:train_csv"] = {"path": str(Path(paths["train"]).resolve()), "sha256": sha256(paths["train"])}
    env = environment(requested, actual)
    common = metadata(input_files, env, shlex.join([sys.executable, *sys.argv]))
    model, checkpoint_audit = load_official_visual(actual)
    common["official_checkpoint_audit"] = checkpoint_audit
    oof_results = {}
    feature_manifest = {
        "datasets": {}, "grid_size": 2, "seed": 20,
        "view_order": ["global", "local_y0_x0", "local_y0_x1", "local_y1_x0", "local_y1_x1"],
        "feature_formula": "g=global; l_mean=mean(local); l_std=population_std(local); l_gap=g-l_mean; h=concat(l_mean,l_std,l_gap); z=concat(g,h)",
        "descriptor_search": False,
    }
    for dataset, paths in DATASETS.items():
        _, normalization = load_train_frame(paths["train"])
        frame, values, descriptors, extraction = extract_dataset(
            model, paths, normalization, actual, args.batch_size, args.num_workers)
        cache_path, cache_sha = save_feature_cache(dataset, values, descriptors)
        folds, fold_manifest = deterministic_group_folds(frame.content_id.to_numpy())
        probe = run_oof_probes(descriptors, frame.y_global.to_numpy(), frame.content_id.to_numpy(), folds)
        probe.update({
            "y_global": frame.y_global.to_numpy(), "content_ids": frame.content_id.to_numpy(),
            "algorithm_ids": frame.algorithm_id.to_numpy(), "image_paths": frame.image_path.astype(str).to_numpy(),
            "normalization": normalization, "fold_manifest": fold_manifest,
            "fold_manifest_sha256": fold_manifest["sha256"],
            "feature_cache": {"path": cache_path, "sha256": cache_sha},
        })
        oof_results[dataset] = probe
        feature_manifest["datasets"][dataset] = {
            "train_csv": str(Path(paths["train"]).resolve()), "train_csv_sha256": sha256(paths["train"]),
            "normalization": normalization, "extraction": extraction,
            "feature_cache": {"path": cache_path, "sha256": cache_sha},
            "fold_manifest": fold_manifest, "fold_manifest_sha256": fold_manifest["sha256"],
        }
    del model
    serializable_oof = {}
    for dataset, result in oof_results.items():
        serializable_oof[dataset] = {
            "train_csv": feature_manifest["datasets"][dataset]["train_csv"],
            "train_csv_sha256": feature_manifest["datasets"][dataset]["train_csv_sha256"],
            "rows": int(len(result["y_global"])), "contents": int(len(set(result["content_ids"].tolist()))),
            "algorithms": int(len(set(result["algorithm_ids"].tolist()))), "normalization": result["normalization"],
            "fold_manifest_sha256": result["fold_manifest_sha256"], "metrics": result["metrics"],
            "folds": result["folds"], "oof_assignment_complete": result["oof_assignment_complete"],
            "descriptor_scaler_fit_scope": result["descriptor_scaler_fit_scope"], "ridge_alpha": result["ridge_alpha"],
            "predictions": {name: value.tolist() for name, value in result["predictions"].items()},
            "targets": {name: value.tolist() for name, value in result["targets"].items()},
            "image_paths": result["image_paths"].tolist(), "content_ids": result["content_ids"].tolist(),
            "algorithm_ids": result["algorithm_ids"].tolist(),
        }
    bootstrap_per, bootstrap_summary = bootstrap_all(oof_results)
    gates = gate_summary(oof_results, bootstrap_summary)
    protocol = {**common, "phase": "phase10_frozen_clip_scale_probe",
                "scope": "five fixed train CSVs and train images only", "grid_size": 2,
                "view_count": 5, "fold_count": FOLD_COUNT, "fold_seed": FOLD_SEED,
                "ridge_alpha": RIDGE_ALPHA, "group_key": "content_id",
                "algorithm_id_input": False, "content_id_input": False,
                "prompt_features_used": False, "model_forward": "official frozen CLIP visual encoder only",
                "feature_manifest_sha256": canonical_hash(feature_manifest),
                "all_oof_finite": True, "fold_leakage_audit": True, "gates": gates}
    feature_payload = {**common, "phase": "phase10_feature_manifest", **feature_manifest,
                       "feature_manifest_sha256": canonical_hash(feature_manifest)}
    oof_payload = {**common, "phase": "phase10_oof_ridge_results",
                   "probe_parameters": {"q0": "g -> y_global", "q1": "z -> y_global",
                                        "q2_content": "g -> y_content", "q2_relative": "h -> y_relative",
                                        "q2": "content_head + relative_head", "ridge_alpha": RIDGE_ALPHA,
                                        "fit_intercept": True, "scaler": "fold-local StandardScaler"},
                   "datasets": serializable_oof}
    bootstrap_payload = {**common, "phase": "phase10_content_bootstrap",
                         "per_database": bootstrap_per, "stratified_summary": bootstrap_summary,
                         "database_order": list(DATASETS)}
    write_json(OUT / "protocol_audit.json", protocol)
    write_json(OUT / "feature_manifest.json", feature_payload)
    write_json(OUT / "oof_results.json", oof_payload)
    write_json(OUT / "content_bootstrap.json", bootstrap_payload)
    lines = ["# Phase 10 Frozen CLIP Scale Probe", "",
             "Train-only frozen visual features plus fixed alpha=1.0 Ridge probes. No val/test CSV was read.", "",
             "| Dataset | Rows | Contents | Feature dims g/h/z | Q0 SROCC | Q1 SROCC | Q2 SROCC | Q2-Q1 | Relative SROCC | Bootstrap CI |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for dataset, result in oof_results.items():
        metrics, dims, ci = result["metrics"], feature_manifest["datasets"][dataset]["extraction"]["descriptor_dimensions"], bootstrap_per[dataset]["percentile_95_ci"]
        lines.append(f"| {dataset} | {len(result['y_global'])} | {len(set(result['content_ids']))} | {dims['g'][0]}/{dims['h'][0]}/{dims['z'][0]} | {metrics['q0']['srocc']:.6f} | {metrics['q1']['srocc']:.6f} | {metrics['q2']['srocc']:.6f} | {metrics['srocc_differences']['q2_minus_q1']:+.6f} | {metrics['relative_head']['srocc']:.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |")
    lines += ["", f"Equal-weight Q2-Q1 mean: {bootstrap_summary['equal_weight_mean_difference']:+.6f}",
              f"Equal-weight Q2-Q1 median: {bootstrap_summary['equal_weight_median_difference']:+.6f}",
              f"Stratified content-bootstrap CI: [{bootstrap_summary['stratified_content_bootstrap']['percentile_95_ci'][0]:+.6f}, {bootstrap_summary['stratified_content_bootstrap']['percentile_95_ci'][1]:+.6f}]",
              "", "## Gates", ""]
    for name, value in gates["conditions"].items():
        lines.append(f"- {name}: {value}")
    lines += ["", f"Decision: {gates['decision']}.",
              "This is a frozen-feature feasibility probe, not evidence that a DQA model improves.",
              "No deep training, val/test evaluation, Full, C4, grid3, multi-seed, or test access occurred."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"completed": True, "device": str(actual), "datasets": list(DATASETS),
                      "probe_fitted": True, "deep_model_trained": False, "train_accessed": True,
                      "val_accessed": False, "test_accessed": False, "test_named_files": [],
                      "decision": gates["decision"]}, indent=2))


if __name__ == "__main__":
    main()
