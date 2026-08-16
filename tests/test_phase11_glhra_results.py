import ast
from pathlib import Path


def test_phase11_result_aggregation_is_read_only_and_train_test_boundaries_are_explicit():
    source = Path("scripts/phase11_glhra_results.py").read_text()
    tree = ast.parse(source)
    called_names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not ({"Adam", "AdamW", "SGD", "CosineAnnealingLR"} & called_names)
    assert "backward" not in {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "_test.csv" not in source
    assert "test_accessed" in source
    assert "test_named_files" in source


def test_expected_phase11_run_matrix_is_fixed():
    source = Path("scripts/phase11_glhra_results.py").read_text()
    for dataset in ("DHQ", "SHRQ-Regular", "SHRQ-Aerial", "exBeDDE", "IVCDehazing"):
        assert dataset in source
    assert "draws=10000" in source
    assert "default_rng(20)" in source
