import csv
import json
from pathlib import Path

import pytest

from scripts.phase12_final_results import DATASETS, STAGES, build_summary


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_fixture(tmp_path):
    output = tmp_path / "outputs"
    artifact = tmp_path / "artifacts"
    entries = []
    runner_pairing = {"datasets": {}, "test_accessed": True}
    for dataset_index, dataset in enumerate(DATASETS):
        runner_pairing["datasets"][dataset] = {
            "rows": 2,
            "image_path_equal": True,
            "raw_mos_equal": True,
            "content_id_equal": True,
            "paired_prediction_rows": 2,
        }
        for stage_index, stage in enumerate(STAGES):
            sha = f"{dataset_index}{stage_index}" * 32
            entries.append({
                "dataset": dataset,
                "stage": stage,
                "checkpoint_sha256": sha,
                "checkpoint": f"/{dataset}/{stage}/best.pt",
                "best_epoch": stage_index + 1,
                "best_val_raw_srocc": 0.5 + 0.01 * stage_index,
                "normalization": f"/{dataset}/{stage}/normalization.json",
                "normalization_sha256": "a" * 64,
                "strict_load_audit": {"strict_visual_key_count": "302/302"},
            })
            root = output / dataset / stage
            root.mkdir(parents=True)
            rows = [
                {
                    "image_path": f"/{dataset}/{index}.png",
                    "raw_mos": str(index + 1),
                    "prediction": str(index + stage_index / 10),
                    "content_id": str(index),
                }
                for index in range(2)
            ]
            with (root / "predictions.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            metrics = {
                "stage": stage,
                "n": 2,
                "raw_srocc": 0.5 + 0.01 * stage_index,
                "raw_krocc": 0.4,
                "raw_plcc": 0.6,
                "raw_rmse": 0.2,
                "logistic_plcc": 0.61,
                "logistic_rmse": 0.19,
                "logistic_fit_method": "fit",
                "logistic_fit_fallback": None,
                "checkpoint": f"/{dataset}/{stage}/best.pt",
                "checkpoint_sha256": sha,
                "source_rows": 2,
                "evaluated_rows": 2,
                "test_accessed": True,
            }
            write_json(root / "metrics.json", metrics)
    write_json(artifact / "final_test_manifest.json", {"entries": entries})
    write_json(artifact / "preflight.json", {
        "all_checkpoint_paths_and_sha_verified": True,
        "all_normalizations_verified": True,
        "excluded_stages_not_selected": True,
    })
    write_json(output / "paired_test_comparison.json", runner_pairing)
    return output, artifact


def test_finalizer_validates_all_ten_without_source_csv(tmp_path, monkeypatch):
    output, artifact = make_fixture(tmp_path)
    monkeypatch.setattr(
        "scripts.phase12_final_results.current_commit", lambda: "f" * 40
    )
    monkeypatch.setattr(
        "scripts.phase12_final_results.environment_record",
        lambda: {"provenance": "test"},
    )
    summary = build_summary(output, artifact)
    assert summary["protocol"]["all_ten_evaluations_complete"] is True
    assert summary["protocol"]["test_evaluated_after_best_selection"] is True
    assert summary["descriptive_aggregate"]["positive_dataset_count"] == 5
    assert set(summary["datasets"]) == set(DATASETS)


def test_finalizer_rejects_pair_order_mismatch(tmp_path, monkeypatch):
    output, artifact = make_fixture(tmp_path)
    path = output / DATASETS[0] / "a1" / "predictions.csv"
    text = path.read_text()
    path.write_text(text.replace(f"/{DATASETS[0]}/0.png", "/wrong.png"))
    monkeypatch.setattr(
        "scripts.phase12_final_results.current_commit", lambda: "f" * 40
    )
    monkeypatch.setattr(
        "scripts.phase12_final_results.environment_record",
        lambda: {"provenance": "test"},
    )
    with pytest.raises(RuntimeError, match="pairing failed"):
        build_summary(output, artifact)


def test_finalizer_has_no_raw_csv_argument_or_bootstrap():
    source = Path("scripts/phase12_final_results.py").read_text()
    assert "--test-csv" not in source
    assert "read_csv" not in source
    assert '"paired_bootstrap_added_post_hoc": False' in source
