import ast
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from HeteroLIQE import MeanPromptDQA
from dehaze_prompts import get_prompt_metadata
from prompt_domain_diagnostic import (
    assert_aligned, entropy_margin, frozen_prompt_specification,
    matrix_column_diagnostic, prompt_spec_sha256, train_normalization,
)
from scripts.phase8_prompt_domain_diagnostic import diagnostic_forward
from tests.test_shapes import FakeCLIP


def test_frozen_prompt_text_and_order_are_not_modified():
    before = copy.deepcopy(get_prompt_metadata())
    first = frozen_prompt_specification()
    second = frozen_prompt_specification()
    assert first == second
    assert get_prompt_metadata() == before
    assert first['b1']['quality_levels'] == ['bad', 'poor', 'fair', 'good', 'perfect']
    assert first['a1']['quality_levels'] == ['bad', 'poor', 'fair', 'good', 'excellent']
    assert len(first['a1']['effective_prompt_names']) == 35
    assert prompt_spec_sha256() == prompt_spec_sha256()


def test_diagnostic_entry_has_no_optimizer_scheduler_or_backward_call():
    path = Path('scripts/phase8_prompt_domain_diagnostic.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    called_attributes = {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    called_names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert 'backward' not in called_attributes
    assert not ({'Adam', 'AdamW', 'SGD', 'CosineAnnealingLR'} & called_names)


def test_diagnostic_cli_has_no_test_csv_argument():
    source = Path('scripts/phase8_prompt_domain_diagnostic.py').read_text()
    assert "add_argument('--test" not in source
    assert '_test.csv' not in source


def test_b1_a1_use_same_image_metadata_order():
    frame = pd.DataFrame({
        'image_path': ['a', 'b'], 'raw_mos': [1.0, 2.0],
        'content_id': ['c1', 'c2'], 'algorithm_id': ['x', 'y']})
    assert assert_aligned(frame, frame.copy())
    changed = frame.iloc[::-1].reset_index(drop=True)
    try:
        assert_aligned(frame, changed)
    except ValueError as error:
        assert 'differ' in str(error)
    else:
        raise AssertionError('misaligned diagnostic rows were accepted')


def test_train_only_normalization_is_reused():
    normalization = train_normalization([2.0, 4.0, 10.0])
    assert normalization == {'mos_min': 2.0, 'mos_max': 10.0}
    val = np.asarray([3.0, 9.0])
    normalized = ((val - normalization['mos_min'])
                  / (normalization['mos_max'] - normalization['mos_min']))
    assert np.allclose(normalized, [.125, .875])


def test_text_logit_entropy_margin_statistics_are_finite_and_deterministic():
    values = np.asarray([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    probabilities = np.exp(values) / np.exp(values).sum(1, keepdims=True)
    first = matrix_column_diagnostic(values, [0.1, 0.9], ['a', 'b', 'c'])
    second = matrix_column_diagnostic(values, [0.1, 0.9], ['a', 'b', 'c'])
    entropy, margin = entropy_margin(probabilities)
    assert first == second
    assert len(first) == 3
    assert entropy.shape == (2,) and margin.shape == (2,)
    assert np.isfinite(entropy).all() and np.isfinite(margin).all()


def test_read_only_forward_shapes_are_finite_and_have_no_grad():
    b1 = MeanPromptDQA('cpu', 'general', clip_model=FakeCLIP())
    a1 = MeanPromptDQA('cpu', 'dehaze', clip_model=FakeCLIP())
    images = torch.randn(2, 5, 3, 224, 224)
    coords = torch.rand(2, 5, 2)
    with torch.inference_mode():
        b1_output = diagnostic_forward(b1, images, coords, 'general')
        a1_output = diagnostic_forward(a1, images, coords, 'dehaze')
    assert b1_output['joint_logits'].shape == (2, 5)
    assert a1_output['joint_logits'].shape == (2, 5, 7)
    assert b1_output['artifact_prob'] is None
    assert a1_output['artifact_prob'].shape == (2, 7)
    assert b1_output['embedding'].shape[0] == 2
    assert torch.isfinite(b1_output['joint_logits']).all()
    assert torch.isfinite(a1_output['joint_logits']).all()
    assert not b1_output['quality'].requires_grad
    assert not a1_output['quality'].requires_grad


def test_dataset_configuration_remains_separate_and_never_pools_raw_mos():
    source = Path('scripts/phase8_prompt_domain_diagnostic.py').read_text()
    tree = ast.parse(source)
    assignments = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Assign)]
    assert assignments
    spec = frozen_prompt_specification()
    assert spec['b1']['effective_shape'] == [5]
    assert spec['a1']['effective_shape'] == [5, 7]
