import ast
from pathlib import Path


def test_phase12_preflight_never_opens_test_paths():
    source = Path("scripts/phase12_final_preflight.py").read_text()
    tree = ast.parse(source)
    assert "pd.read_csv" not in source
    assert ".stat()" not in source
    assert "test_paths_inspected" in source
    assert "test_accessed" in source
    assert "sha256(checkpoint)" in source
    calls = {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "DataLoader" not in calls


def test_final_runner_is_manual_only_and_pair_checks_are_present():
    source = Path("commands/run_phase12_final_test.sh").read_text()
    assert "evaluate_dqa.py" in source
    assert "paired_test_comparison.json" in source
    assert "test_csv_expected_path" in source
    assert "--stage" in source
