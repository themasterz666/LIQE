import ast
from pathlib import Path

import numpy as np

from frozen_clip_scale_probe import (
    RIDGE_ALPHA, content_bootstrap_difference, descriptor_arrays,
    deterministic_group_folds, run_oof_probes,
)


def synthetic_views(rows=20, dim=4):
    return np.random.default_rng(20).normal(size=(rows, 5, dim))


def test_preregistered_descriptor_shapes_and_formula():
    views = synthetic_views(rows=3, dim=4)
    values = descriptor_arrays(views)
    assert set(values) == {"g", "l_mean", "l_std", "l_gap", "h", "z"}
    assert values["g"].shape == (3, 4)
    assert values["h"].shape == (3, 12)
    assert values["z"].shape == (3, 16)
    assert np.allclose(values["l_mean"], views[:, 1:].mean(axis=1))
    assert np.allclose(values["l_std"], views[:, 1:].std(axis=1, ddof=0))
    assert np.allclose(values["l_gap"], views[:, 0] - values["l_mean"])


def test_group_folds_are_disjoint_deterministic_and_assign_each_row_once():
    groups = np.repeat([f"content-{index}" for index in range(10)], 2)
    first_folds, first_manifest = deterministic_group_folds(groups)
    second_folds, second_manifest = deterministic_group_folds(groups)
    assert first_manifest == second_manifest
    assigned = np.zeros(len(groups), dtype=int)
    for fold in first_folds:
        assert not set(fold["train_contents"]) & set(fold["heldout_contents"])
        assigned[fold["heldout_index"]] += 1
    assert np.all(assigned == 1)
    assert first_manifest["sha256"] == second_manifest["sha256"]


def test_closed_form_ridge_is_fold_local_and_produces_finite_oof():
    descriptors = descriptor_arrays(synthetic_views(rows=20, dim=4))
    groups = np.repeat([f"content-{index}" for index in range(10)], 2)
    target = np.linspace(0, 1, len(groups))
    folds, _ = deterministic_group_folds(groups)
    result = run_oof_probes(descriptors, target, groups, folds)
    assert result["ridge_alpha"] == RIDGE_ALPHA
    assert result["oof_assignment_complete"] is True
    assert all(np.isfinite(value).all() for value in result["predictions"].values())
    for fold in result["folds"]:
        for head in ("q0", "q1", "content_head", "relative_head"):
            assert fold["heads"][head]["outer_training_fold_only"] is True
            assert fold["heads"][head]["scaler_fit_rows"] == 16
    assert result["metrics"]["q0"]["srocc"] is not None


def test_content_bootstrap_is_deterministic_and_content_grouped():
    groups = np.repeat(["a", "b", "c", "d", "e"], 3)
    target = np.tile([0.1, 0.5, 0.9], 5)
    q1 = target + np.linspace(.2, -.2, len(target))
    q2 = target + np.linspace(.1, -.1, len(target))
    first, _ = content_bootstrap_difference(target, q1, q2, groups, draws=100, seed=20)
    second, _ = content_bootstrap_difference(target, q1, q2, groups, draws=100, seed=20)
    assert first == second
    assert first["draws"] == 100
    assert len(first["percentile_95_ci"]) == 2


def test_phase10_entry_has_no_optimizer_backward_or_val_test_csv_paths():
    source = Path("scripts/phase10_frozen_clip_scale_probe.py").read_text()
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
    assert not ({"Adam", "AdamW", "SGD", "CosineAnnealingLR"} & called_names)
    assert "_val.csv" not in source
    assert "_test.csv" not in source
    assert "algorithm_id_input\": False" in source
    assert "content_id_input\": False" in source
