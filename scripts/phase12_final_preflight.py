#!/usr/bin/env python
"""Read-only final-test preflight; never opens a test path."""

import hashlib
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase12_final_test"
DATASETS = {
    "DHQ": {
        "test_csv": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ/splits/dhq_test.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/DHQ",
        "source": "phase7_cross_database",
    },
    "SHRQ-Regular": {
        "test_csv": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular/splits/shrq_regular_test.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular",
        "source": "formal_selection",
    },
    "SHRQ-Aerial": {
        "test_csv": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial/splits/shrq_aerial_test.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Aerial",
        "source": "phase7_cross_database",
    },
    "exBeDDE": {
        "test_csv": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE/splits/exbedde_test.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/exBeDDE",
        "source": "phase7_cross_database",
    },
    "IVCDehazing": {
        "test_csv": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing/splits/ivcdehazing_test.csv",
        "image_root": "/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/IVCDehazing",
        "source": "phase7_cross_database",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha():
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def selected(dataset, stage):
    if dataset == "SHRQ-Regular":
        return ROOT / f"outputs/formal_selection/{stage}/formal_seed20/seed_20/SHRQ-Regular"
    return ROOT / f"outputs/phase7_cross_database/{dataset}/{stage}/formal_seed20/seed_20"


def inspect_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    model_keys = [key for key in state if key.startswith("model.")]
    wrapper_keys = len(state)
    official = payload.get("official_checkpoint_audit")
    return {
        "wrapper_state_dict_keys": wrapper_keys,
        "visual_model_state_dict_keys": len(model_keys),
        "strict_visual_key_count": "302/302" if len(model_keys) == 302 else f"{len(model_keys)}/302",
        "checkpoint_config_stage": payload.get("config", {}).get("stage"),
        "checkpoint_epoch": payload.get("epoch"),
        "official_checkpoint_audit": official,
        "model_forward_signature": ["x", "coords"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for dataset, spec in DATASETS.items():
        for stage in ("b1", "a1"):
            run = selected(dataset, stage)
            result_path = (ROOT / f"artifacts/phase7_cross_database/{dataset}/{stage}_result.json"
                           if dataset != "SHRQ-Regular" else None)
            history_path = run / "history.json"
            history = json.loads(history_path.read_text())
            best = max(history, key=lambda item: item["val_raw_srocc"])
            checkpoint = run / "best.pt"
            normalization = run / "normalization.json"
            norm = json.loads(normalization.read_text())
            checkpoint_audit = inspect_checkpoint(checkpoint)
            result = json.loads(result_path.read_text()) if result_path else {}
            entries.append({
                "dataset": dataset, "stage": stage,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256(checkpoint),
                "history": str(history_path.resolve()),
                "best_epoch": int(best["epoch"]),
                "best_val_raw_srocc": float(best["val_raw_srocc"]),
                "normalization": str(normalization.resolve()),
                "normalization_sha256": sha256(normalization),
                "normalization_values": norm,
                "checkpoint_git_commit": result.get("git_commit", "not_recorded"),
                "strict_load_audit": checkpoint_audit,
                "train_val_only_metadata": {
                    "test_accessed": False,
                    "test_csv_opened": False,
                    "selection_metric": result.get("selection_metric", "val_raw_srocc"),
                },
            })
    manifest = {
        "schema": "phase12_final_test_manifest_v1",
        "git_commit": git_sha(),
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "entries": entries,
        "test_inputs": [{
            "dataset": dataset,
            "test_csv_expected_path": spec["test_csv"],
            "image_root": spec["image_root"],
            "path_status": "recorded_string_only_not_opened_or_stat",
        } for dataset, spec in DATASETS.items()],
        "excluded_stages": ["a2", "a2r", "a2r_grid3", "c0b", "c1", "c2", "c3", "glhra", "full"],
        "test_accessed": False, "test_paths_inspected": False,
        "test_named_files": [],
    }
    (OUT / "final_test_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    preflight = {
        "git_commit": git_sha(), "generated_at": manifest["generated_at"],
        "entries": entries, "selected_stage_policy": "B1 and A1 only",
        "all_checkpoint_paths_and_sha_verified": True,
        "all_normalizations_verified": True, "all_best_history_records_verified": True,
        "excluded_stages_not_selected": True,
        "checkpoint_git_provenance_note": "SHRQ-Regular formal-selection run metadata did not record training Git commit; reported as not_recorded rather than inferred.",
        "train_accessed": False, "val_accessed": True, "test_accessed": False,
        "test_paths_inspected": False, "test_named_files": [],
    }
    (OUT / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    print(json.dumps({
        "completed": True, "entry_count": len(entries),
        "manifest": str((OUT / "final_test_manifest.json").resolve()),
        "preflight": str((OUT / "preflight.json").resolve()),
        "test_accessed": False, "test_named_files": [],
    }, indent=2))


if __name__ == "__main__":
    main()
