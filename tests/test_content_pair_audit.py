import pandas as pd

from scripts.audit_content_pairs import (
    ContentPairSampler, analyze_frame, build_content_pairs,
)


def synthetic_frame():
    return pd.DataFrame({
        'image_path': ['a0', 'a1', 'a2', 'b0', 'b1'],
        'mos': [0.0, 50.0, 100.0, 40.0, 41.0],
        'content_id': ['a', 'a', 'a', 'b', 'b'],
        'algorithm_id': ['x', 'y', 'z', 'x', 'x'],
        'dataset': ['synthetic'] * 5,
    })


def test_pair_construction_filters_ties_and_never_crosses_content():
    frame = synthetic_frame()
    frame['normalized_mos'] = frame['mos'] / 100.0
    pairs = build_content_pairs(frame, threshold=.05)
    flat = [pair for values in pairs.values() for pair in values]
    assert len(flat) == 3
    assert {pair['content_id'] for pair in flat} == {'a'}
    for pair in flat:
        assert frame.at[pair['left_index'], 'content_id'] == 'a'
        assert frame.at[pair['right_index'], 'content_id'] == 'a'
        assert pair['label'] in (-1, 1)
        assert pair['abs_normalized_mos_difference'] >= .05


def test_content_pair_sampler_is_fixed_seed_and_bounded_per_content():
    pairs = {
        'a': [{'content_id': 'a', 'left_index': i, 'right_index': i + 1,
               'label': 1, 'abs_normalized_mos_difference': .2,
               'left_algorithm_id': 'x', 'right_algorithm_id': 'y'}
              for i in range(12)],
        'b': [{'content_id': 'b', 'left_index': 20, 'right_index': 21,
               'label': -1, 'abs_normalized_mos_difference': .3,
               'left_algorithm_id': 'q', 'right_algorithm_id': 'r'}],
    }
    first = ContentPairSampler(pairs, seed=20).sample_epoch()
    second = ContentPairSampler(pairs, seed=20).sample_epoch()
    assert first == second
    assert sum(pair['content_id'] == 'a' for pair in first) == 8
    assert sum(pair['content_id'] == 'b' for pair in first) == 1


def test_analyze_frame_reports_thresholds_coverage_and_train_only_flags():
    report = analyze_frame(synthetic_frame(), 'synthetic')
    assert report['status'] == 'ok'
    assert report['test_accessed'] is False
    assert report['val_accessed'] is False
    assert report['sample_coverage_group_size_ge_2'] == 1.0
    assert report['all_within_content_unordered_image_pair_count'] == 4
    assert report['thresholds']['0.05']['valid_pair_count'] == 3
    assert report['thresholds']['0.05']['covered_sample_count'] == 3
    assert report['sampler_dry_run_at_0.05']['content_count'] == 1
    assert report['content_algorithm_audit']['content_algorithm_pairs_with_duplicate_images'] == 1


def test_analyze_frame_reports_missing_metadata_without_guessing():
    report = analyze_frame(pd.DataFrame({'image_path': ['x'], 'mos': [1.0]}), 'bad')
    assert report['status'] == 'missing_required_columns'
    assert set(report['missing_required_columns']) == {'content_id', 'algorithm_id'}
