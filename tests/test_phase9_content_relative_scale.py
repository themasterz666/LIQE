import ast
from pathlib import Path

import numpy as np
import pandas as pd

from content_relative_scale import content_pair_audit, content_relative_transforms
from scripts.phase9_content_relative_scale_audit import paired_prediction_order_agreement


def toy_frame():
    return pd.DataFrame({
        "image_path": ["a0", "a1", "a2", "b0", "b1"],
        "mos": [10.0, 20.0, 30.0, 40.0, 41.0],
        "content_id": ["a", "a", "a", "b", "b"],
        "algorithm_id": ["x", "y", "z", "x", "y"],
    })


def test_transforms_are_group_local_and_input_is_unchanged():
    frame = toy_frame()
    original = frame.copy(deep=True)
    transformed = content_relative_transforms(frame, 10.0, 41.0)
    pd.testing.assert_frame_equal(frame, original)
    assert np.allclose(transformed.loc[:2, "y_content_rank"], [0.0, 0.5, 1.0])
    assert np.allclose(transformed.loc[3:, "y_content_minmax"], [0.0, 1.0])
    assert np.isclose(transformed.loc[0, "y_content_minmax"],
                      transformed.loc[3, "y_content_minmax"])
    assert not np.isclose(transformed.loc[1, "y_content_minmax"],
                          transformed.loc[3, "y_global"])


def test_pair_audit_never_crosses_content_and_filters_gap():
    transformed = content_relative_transforms(toy_frame(), 10.0, 41.0)
    audit = content_pair_audit(transformed, threshold=0.05)
    assert audit["all_unordered_pairs"] == 4
    assert audit["valid_pairs"] == 3
    assert audit["valid_pair_global_content_order_consistency"] == 1.0


def test_phase9_script_is_read_only_and_has_no_training_entrypoints():
    source = Path("scripts/phase9_content_relative_scale_audit.py").read_text()
    tree = ast.parse(source)
    called_attributes = {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    called_names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "backward" not in called_attributes
    assert not ({"Adam", "AdamW", "SGD", "CosineAnnealingLR", "Optimizer"} & called_names)
    assert "add_argument" not in source
    assert "_test.csv" not in source
    assert "test_accessed" in source
    assert "test_named_files" in source


def test_five_datasets_are_kept_separate_in_source():
    source = Path("scripts/phase9_content_relative_scale_audit.py").read_text()
    for dataset in ("DHQ", "SHRQ-Regular", "SHRQ-Aerial", "exBeDDE", "IVCDehazing"):
        assert dataset in source
    assert "raw_mos_concatenated_across_datasets" in source


def test_pairwise_prediction_order_agreement_is_numeric_and_deterministic():
    first = paired_prediction_order_agreement([0.1, 0.4, 0.3], [0.2, 0.5, 0.1])
    second = paired_prediction_order_agreement([0.1, 0.4, 0.3], [0.2, 0.5, 0.1])
    assert first == second
    assert first == {"comparable_pairs": 3, "agreeing_pairs": 2,
                     "agreement_ratio": 2 / 3}
