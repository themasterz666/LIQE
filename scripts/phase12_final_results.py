#!/usr/bin/env python3
"""Summarize the completed Phase 12 campaign without opening source CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DATASETS = ("DHQ", "SHRQ-Regular", "SHRQ-Aerial", "exBeDDE", "IVCDehazing")
STAGES = ("b1", "a1")
PAIR_KEYS = ("image_path", "raw_mos", "content_id")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read existing Phase 12 outputs and write the frozen summary."
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/phase12_final_test")
    )
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("artifacts/phase12_final_test")
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_predictions(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty predictions: {path}")
    for index, row in enumerate(rows):
        for key in ("raw_mos", "prediction"):
            value = float(row[key])
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite {key} at {path}:{index + 2}")
    return rows


def current_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def environment_record():
    import torch
    import torchvision

    return {
        "provenance": "read_only_summary_process_not_evaluation_process",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available_in_summary_process": torch.cuda.is_available(),
        "gpu_in_summary_process": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "deterministic_algorithms_in_summary_process": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_deterministic_in_summary_process": torch.backends.cudnn.deterministic,
    }


def stage_record(dataset, stage, output_root, manifest_entry):
    stage_root = output_root / dataset / stage
    metrics_path = stage_root / "metrics.json"
    predictions_path = stage_root / "predictions.csv"
    metrics = load_json(metrics_path)
    rows = read_predictions(predictions_path)

    required = {
        "raw_srocc",
        "raw_krocc",
        "raw_plcc",
        "raw_rmse",
        "logistic_plcc",
        "logistic_rmse",
        "logistic_fit_method",
        "logistic_fit_fallback",
        "checkpoint_sha256",
        "source_rows",
        "evaluated_rows",
        "test_accessed",
    }
    missing = sorted(required - metrics.keys())
    if missing:
        raise RuntimeError(f"{dataset}/{stage}: missing metric keys {missing}")
    if metrics["stage"] != stage or not metrics["test_accessed"]:
        raise RuntimeError(f"{dataset}/{stage}: stage/test audit mismatch")
    if metrics["checkpoint_sha256"] != manifest_entry["checkpoint_sha256"]:
        raise RuntimeError(f"{dataset}/{stage}: checkpoint SHA mismatch")
    expected_rows = len(rows)
    for key in ("n", "source_rows", "evaluated_rows"):
        if int(metrics[key]) != expected_rows:
            raise RuntimeError(f"{dataset}/{stage}: {key} does not match predictions")
    numeric_metrics = (
        "raw_srocc",
        "raw_krocc",
        "raw_plcc",
        "raw_rmse",
        "logistic_plcc",
        "logistic_rmse",
    )
    if not all(math.isfinite(float(metrics[key])) for key in numeric_metrics):
        raise RuntimeError(f"{dataset}/{stage}: non-finite metric")

    return {
        "checkpoint": metrics["checkpoint"],
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "best_epoch": manifest_entry["best_epoch"],
        "best_val_raw_srocc": manifest_entry["best_val_raw_srocc"],
        "normalization": manifest_entry["normalization"],
        "normalization_sha256": manifest_entry["normalization_sha256"],
        "strict_load_audit": manifest_entry["strict_load_audit"],
        "metrics": {key: metrics[key] for key in numeric_metrics},
        "logistic_fit_method": metrics["logistic_fit_method"],
        "logistic_fit_fallback": metrics["logistic_fit_fallback"],
        "source_rows": int(metrics["source_rows"]),
        "evaluated_rows": int(metrics["evaluated_rows"]),
        "finite_prediction_rows": expected_rows,
        "metrics_path": str(metrics_path.resolve()),
        "predictions_path": str(predictions_path.resolve()),
        "metrics_sha256": sha256(metrics_path),
        "predictions_sha256": sha256(predictions_path),
    }, rows


def render_markdown(summary):
    lines = [
        "# Phase 12 Final Test Results",
        "",
        "This is the read-only summary of the single frozen final-test campaign. "
        "No checkpoint, normalization, prompt, structure, or metric was selected "
        "after observing test results.",
        "",
        f"- Git commit: `{summary['git_commit']}`",
        "- `test_accessed=true`",
        "- `test_evaluated_after_best_selection=true`",
        "- All structures and checkpoints are permanently frozen.",
        "- No paired bootstrap was preregistered by the final-test runner; none was added post hoc.",
        "- The runner requested CUDA, but the actual evaluation device was not persisted in its outputs.",
        "",
        "## Test metrics",
        "",
        "| Dataset | Stage | Rows | SROCC | KROCC | raw PLCC | raw RMSE | logistic PLCC | logistic RMSE | fit/fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        record = summary["datasets"][dataset]
        for stage in STAGES:
            item = record[stage]
            metric = item["metrics"]
            fallback = item["logistic_fit_fallback"] or "none"
            lines.append(
                f"| {dataset} | {stage.upper()} | {item['evaluated_rows']} | "
                f"{metric['raw_srocc']:.10f} | {metric['raw_krocc']:.10f} | "
                f"{metric['raw_plcc']:.10f} | {metric['raw_rmse']:.10f} | "
                f"{metric['logistic_plcc']:.10f} | {metric['logistic_rmse']:.10f} | "
                f"{item['logistic_fit_method']} / {fallback} |"
            )

    lines.extend(
        [
            "",
            "## Paired comparison",
            "",
            "| Dataset | A1 - B1 raw SROCC | Pair rows | image_path | raw_mos | content_id |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset in DATASETS:
        item = summary["datasets"][dataset]
        pairing = item["pairing_audit"]
        lines.append(
            f"| {dataset} | {item['a1_minus_b1_raw_srocc']:+.10f} | "
            f"{pairing['rows']} | {pairing['image_path_equal']} | "
            f"{pairing['raw_mos_equal']} | {pairing['content_id_equal']} |"
        )
    aggregate = summary["descriptive_aggregate"]
    lines.extend(
        [
            "",
            f"Positive A1-B1 datasets: `{aggregate['positive_dataset_count']}/5`; "
            f"equal-weight mean: `{aggregate['equal_weight_mean']:+.10f}`; "
            f"median: `{aggregate['equal_weight_median']:+.10f}`.",
            "",
            "## Checkpoints",
            "",
            "| Dataset | Stage | Best epoch | Best val SROCC | Checkpoint SHA-256 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for dataset in DATASETS:
        for stage in STAGES:
            item = summary["datasets"][dataset][stage]
            lines.append(
                f"| {dataset} | {stage.upper()} | {item['best_epoch']} | "
                f"{item['best_val_raw_srocc']:.10f} | `{item['checkpoint_sha256']}` |"
            )
    lines.extend(
        [
            "",
            "All ten runs have equal `source_rows`, `evaluated_rows`, finite prediction "
            "rows, and paired rows. Logistic mapping was used only for PLCC/RMSE; "
            "raw predictions were used for SROCC/KROCC.",
            "",
            "No GLHRA, A2/A2R, C0B/C1/C2/C3, Full, C4, grid-3, or multi-seed "
            "branch was evaluated in Phase 12. No new experiment was started from these results.",
            "",
        ]
    )
    return "\n".join(lines)


def build_summary(output_root: Path, artifact_root: Path):
    manifest_path = artifact_root / "final_test_manifest.json"
    preflight_path = artifact_root / "preflight.json"
    paired_path = output_root / "paired_test_comparison.json"
    manifest = load_json(manifest_path)
    preflight = load_json(preflight_path)
    runner_pairing = load_json(paired_path)
    entries = {(entry["dataset"], entry["stage"]): entry for entry in manifest["entries"]}
    if set(entries) != {(dataset, stage) for dataset in DATASETS for stage in STAGES}:
        raise RuntimeError("manifest does not contain exactly five datasets x B1/A1")

    datasets = {}
    differences = []
    for dataset in DATASETS:
        dataset_result = {}
        prediction_rows = {}
        for stage in STAGES:
            record, rows = stage_record(
                dataset, stage, output_root, entries[(dataset, stage)]
            )
            dataset_result[stage] = record
            prediction_rows[stage] = rows

        pairing = {
            "rows": len(prediction_rows["b1"]),
            "image_path_equal": all(
                left["image_path"] == right["image_path"]
                for left, right in zip(prediction_rows["b1"], prediction_rows["a1"])
            ),
            "raw_mos_equal": all(
                float(left["raw_mos"]) == float(right["raw_mos"])
                for left, right in zip(prediction_rows["b1"], prediction_rows["a1"])
            ),
            "content_id_equal": all(
                left["content_id"] == right["content_id"]
                for left, right in zip(prediction_rows["b1"], prediction_rows["a1"])
            ),
            "finite_predictions": True,
        }
        if len(prediction_rows["b1"]) != len(prediction_rows["a1"]) or not all(
            pairing[key] for key in ("image_path_equal", "raw_mos_equal", "content_id_equal")
        ):
            raise RuntimeError(f"{dataset}: B1/A1 prediction pairing failed")
        recorded_pairing = runner_pairing["datasets"][dataset]
        if pairing["rows"] != recorded_pairing["rows"] or not all(
            recorded_pairing[f"{key}_equal"] for key in PAIR_KEYS
        ):
            raise RuntimeError(f"{dataset}: runner pairing audit mismatch")
        difference = (
            dataset_result["a1"]["metrics"]["raw_srocc"]
            - dataset_result["b1"]["metrics"]["raw_srocc"]
        )
        differences.append(difference)
        dataset_result["a1_minus_b1_raw_srocc"] = difference
        dataset_result["pairing_audit"] = pairing
        datasets[dataset] = dataset_result

    return {
        "schema": "phase12_final_results_v1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "git_commit": current_commit(),
        "environment": environment_record(),
        "campaign": {
            "command": "bash commands/run_phase12_final_test.sh",
            "requested_device": "cuda",
            "actual_evaluation_device": "not_persisted_by_evaluator",
            "paired_bootstrap_preregistered": False,
            "paired_bootstrap_added_post_hoc": False,
        },
        "datasets": datasets,
        "descriptive_aggregate": {
            "positive_dataset_count": sum(value > 0 for value in differences),
            "dataset_count": len(differences),
            "equal_weight_mean": statistics.fmean(differences),
            "equal_weight_median": statistics.median(differences),
        },
        "protocol": {
            "all_ten_evaluations_complete": True,
            "all_source_evaluated_finite_counts_equal": True,
            "all_b1_a1_rows_paired": True,
            "test_accessed": True,
            "test_evaluated_after_best_selection": True,
            "test_named_files": [],
            "structures_and_checkpoints_permanently_frozen": True,
            "failed_branches_evaluated": False,
            "new_experiment_started": False,
            "raw_rank_metrics_use_raw_predictions": True,
            "logistic_mapping_used_only_for_plcc_rmse": True,
        },
        "inputs": {
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256(manifest_path),
            "preflight": str(preflight_path.resolve()),
            "preflight_sha256": sha256(preflight_path),
            "runner_pairing": str(paired_path.resolve()),
            "runner_pairing_sha256": sha256(paired_path),
            "preflight_all_checkpoint_paths_and_sha_verified": preflight[
                "all_checkpoint_paths_and_sha_verified"
            ],
            "preflight_all_normalizations_verified": preflight[
                "all_normalizations_verified"
            ],
            "preflight_excluded_stages_not_selected": preflight[
                "excluded_stages_not_selected"
            ],
        },
    }


def main():
    args = parse_args()
    summary = build_summary(args.output_root, args.artifact_root)
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    json_path = args.artifact_root / "final_results.json"
    markdown_path = args.artifact_root / "FINAL_RESULTS.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({
        "summary_json": str(json_path.resolve()),
        "summary_markdown": str(markdown_path.resolve()),
        "all_ten_evaluations_complete": True,
        "test_accessed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
