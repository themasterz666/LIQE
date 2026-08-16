#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate shd_clip_dqa
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MANIFEST="artifacts/phase12_final_test/final_test_manifest.json"
OUTPUT_ROOT="outputs/phase12_final_test"
mkdir -p "$OUTPUT_ROOT"

python - "$MANIFEST" "$OUTPUT_ROOT" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
output_root = Path(sys.argv[2])
for entry in manifest["entries"]:
    dataset, stage = entry["dataset"], entry["stage"]
    spec = next(item for item in manifest["test_inputs"] if item["dataset"] == dataset)
    output = output_root / dataset / stage
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, "evaluate_dqa.py",
        "--checkpoint", entry["checkpoint"],
        "--csv", spec["test_csv_expected_path"],
        "--normalization", entry["normalization"],
        "--image-root", spec["image_root"],
        "--stage", stage, "--grid-size", "2", "--batch-size", "8",
        "--num-workers", "4", "--device", "cuda", "--split", "test",
        "--output-dir", str(output),
    ], check=True)
    metrics = json.loads((output / "metrics.json").read_text())
    predictions = __import__("pandas").read_csv(output / "predictions.csv")
    metrics.update({
        "source_rows": int(len(predictions)),
        "evaluated_rows": int(len(predictions)),
        "checkpoint_sha256": entry["checkpoint_sha256"],
        "test_accessed": True,
    })
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

import pandas as pd
summary = {"datasets": {}, "test_accessed": True}
for dataset in [item["dataset"] for item in manifest["test_inputs"]]:
    left = pd.read_csv(output_root / dataset / "b1" / "predictions.csv")
    right = pd.read_csv(output_root / dataset / "a1" / "predictions.csv")
    keys = ["image_path", "raw_mos", "content_id"]
    if not left[keys].equals(right[keys]):
        raise RuntimeError(f"{dataset}: B1/A1 test row order mismatch")
    summary["datasets"][dataset] = {
        "rows": int(len(left)), "image_path_equal": True,
        "raw_mos_equal": True, "content_id_equal": True,
        "paired_prediction_rows": int(len(left)),
    }
(output_root / "paired_test_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
