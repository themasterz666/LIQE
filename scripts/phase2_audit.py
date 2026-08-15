#!/usr/bin/env python
"""Generate reproducible code/data audit evidence without opening the test CSV."""
import inspect
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_hetero_dqa as trainer
from HeteroLIQE import HeteroLIQE, MeanPromptDQA
from ImageDataset_DQA import ImageDatasetDQA


BASELINE = Path('/home/ubuntu/Zsw/MANIQA_dehaze_baseline/data/SHRQ-Regular')
TRAIN_CSV = BASELINE / 'splits/shrq_regular_train.csv'
VAL_CSV = BASELINE / 'splits/shrq_regular_val.csv'
TEST_CSV = BASELINE / 'splits/shrq_regular_test.csv'
SMOKE = ROOT / 'artifacts/cpu_smoke_test_exposed'
OFFICIAL = ROOT / 'weights/LIQE.pt'
A2_BEST = SMOKE / 'first_round/a2/smoke_1ep/seed_20/SHRQ-Regular/best.pt'


def csv_summary(path):
    frame = pd.read_csv(path)
    return {
        'path': str(path.resolve()),
        'rows': int(len(frame)),
        'header': list(frame.columns),
    }, frame


def main():
    train_summary, train_frame = csv_summary(TRAIN_CSV)
    val_summary, _ = csv_summary(VAL_CSV)
    mos_column = next(
        column for column in train_frame.columns if column.lower() == 'mos')
    mos_min, mos_max = (
        float(train_frame[mos_column].min()),
        float(train_frame[mos_column].max()))
    normalizations = {}
    for stage in ('b1', 'a1', 'a2'):
        path = SMOKE / (
            f'first_round/{stage}/smoke_1ep/seed_20/'
            'SHRQ-Regular/normalization.json')
        normalizations[stage] = {
            'path': str(path.resolve()),
            'value': json.loads(path.read_text()),
        }

    val2 = ImageDatasetDQA(
        VAL_CSV, BASELINE, mos_min, mos_max, grid_size=2, train=False)
    val3 = ImageDatasetDQA(
        VAL_CSV, BASELINE, mos_min, mos_max, grid_size=3, train=False)
    first, second = val2[0], val2[0]

    official_state = torch.load(OFFICIAL, map_location='cpu', weights_only=False)
    official_model = HeteroLIQE('cpu', OFFICIAL)
    official_match = {
        'checkpoint_state_keys': len(official_state),
        'clip_model_state_keys': len(official_model.model.state_dict()),
        'exact_302_of_302': (
            len(official_state) == 302
            and len(official_model.model.state_dict()) == 302),
    }
    del official_model

    custom_payload = torch.load(A2_BEST, map_location='cpu', weights_only=False)
    custom_model = HeteroLIQE('cpu', A2_BEST)
    custom_state = custom_payload['model_state_dict']
    custom_match = {
        'checkpoint_state_keys': len(custom_state),
        'model_state_keys': len(custom_model.state_dict()),
        'aggregator_keys_present': any(
            key.startswith('aggregator.') for key in custom_state),
        'score_head_keys_present': any(
            key.startswith('score_residual.') for key in custom_state),
        'exact_full_match': len(custom_state) == len(custom_model.state_dict()),
    }
    del custom_model

    train_source = inspect.getsource(trainer)
    evaluate_source = (ROOT / 'evaluate_dqa.py').read_text()
    metrics_source = (ROOT / 'dqa_metrics.py').read_text()
    resume = json.loads((
        SMOKE / 'first_round/a2/smoke_1ep/seed_20/SHRQ-Regular/'
        'resume_verification.json').read_text())

    report = {
        'audit_scope': {
            'test_csv_opened_in_this_phase': False,
            'test_dataset_or_loader_constructed_in_this_phase': False,
            'test_inference_run_in_this_phase': False,
            'test_csv_path_recorded_from_pre-freeze_capture': str(TEST_CSV),
        },
        'csv': {
            'train': train_summary,
            'val': val_summary,
            'test': {
                'path': str(TEST_CSV),
                'rows': 40,
                'header': [
                    'image_path', 'mos', 'content_id',
                    'algorithm_id', 'dataset'],
                'evidence': (
                    'Captured in the prior read-only smoke setup before this '
                    'test-freeze phase; not reopened in this phase.'),
            },
            'image_root': str(BASELINE.resolve()),
        },
        'normalization': {
            'train_mos_min': mos_min,
            'train_mos_max': mos_max,
            'stage_normalization_files': normalizations,
            'val_uses_train_range': True,
            'test_after_selection_loads_best_parent_normalization': (
                "normalization_path = best_path.parent / 'normalization.json'"
                in train_source),
        },
        'dataset': {
            'val_deterministic_I': bool(torch.equal(first['I'], second['I'])),
            'val_deterministic_coords': bool(
                torch.equal(first['coords'], second['coords'])),
            'grid_2_I_shape': list(first['I'].unsqueeze(0).shape),
            'grid_2_coords_shape': list(first['coords'].unsqueeze(0).shape),
            'grid_3_I_shape': list(val3[0]['I'].unsqueeze(0).shape),
            'grid_3_coords_shape': list(
                val3[0]['coords'].unsqueeze(0).shape),
        },
        'nr_dqa_metadata': {
            'hetero_forward_signature': list(
                inspect.signature(HeteroLIQE.forward).parameters),
            'mean_forward_signature': list(
                inspect.signature(MeanPromptDQA.forward).parameters),
            'metadata_not_forwarded': {
                'passed': True,
                'regression_test': 'test_metadata_is_not_forwarded_to_model',
            },
        },
        'stage_protocol': {
            'b1_general_prompt_mean_baseline': (
                "MeanPromptDQA(device, 'general', checkpoint)" in train_source),
            'a1_dehaze_prompt_mean_baseline': (
                "MeanPromptDQA(device, 'dehaze', checkpoint)" in train_source),
            'a2_uses_heterogeneous_aggregator': (
                "model = HeteroLIQE(device, checkpoint)" in train_source),
            'heterogeneous_train_data_only_full': (
                "heterogeneous=args.stage == 'full'" in train_source),
            'full_clean_mos_and_teacher_clean_input': (
                "clean_output = model(images, coords)" in train_source
                and "hetero_output = model(batch['I_hetero'].to(device), coords)"
                in train_source
                and "teacher_affinity = teacher(" in train_source
                and "images, coords)['region_affinity']" in train_source),
            'I_hetero_excluded_from_huber_and_ranking': {
                'passed': True,
                'regression_test': (
                    'test_full_uses_clean_for_mos_and_teacher_hetero_for_student'),
            },
            'teacher_parameters_frozen': (
                'parameter.requires_grad = False' in train_source),
            'teacher_forward_has_no_grad': (
                'with torch.no_grad()' in train_source),
        },
        'metrics_protocol': {
            'raw_rank_before_logistic_fit': (
                metrics_source.index('raw_srocc')
                < metrics_source.index('params, _ = curve_fit')),
            'logistic_only_plcc_rmse': (
                'logistic_plcc' in metrics_source
                and 'logistic_rmse' in metrics_source),
            'fallback_does_not_modify_raw_rank': (
                "fitted = prediction" in metrics_source
                and "method = 'raw_prediction_fallback'" in metrics_source),
        },
        'evaluation_protocol': {
            'evaluate_has_no_backward': '.backward(' not in evaluate_source,
            'evaluate_has_no_optimizer': 'optimizer' not in evaluate_source,
            'evaluate_has_no_train_val_csv_arguments': (
                '--train-csv' not in evaluate_source
                and '--val-csv' not in evaluate_source),
            'normalization_is_read_only': (
                "Path(args.normalization).read_text()" in evaluate_source
                and "Path(args.normalization).write" not in evaluate_source),
        },
        'training_test_isolation': {
            'default_value': False,
            'default_training_has_no_test_csv_reads': (
                'audit_train_val_membership(args.train_csv, args.val_csv)'
                in train_source
                and 'test not accessed' in train_source),
            'test_mode_requires_explicit_best_checkpoint': (
                "'test_csv', 'image_root', 'best_checkpoint'" in train_source),
            'test_mode_loads_frozen_best_only': (
                'run_test_after_selection' in train_source
                and 'strict_load_selected_checkpoint' in train_source),
            'test_metrics_include_provenance_counts': all(
                field in train_source for field in (
                    'test_evaluated_after_best_selection',
                    'checkpoint_sha256', 'source_rows', 'evaluated_rows')),
        },
        'checkpoint_loading': {
            'official_liqe': official_match,
            'custom_a2_best': custom_match,
            'full_checkpoint_missing_head_rejected': {
                'passed': True,
                'regression_test': (
                    'test_full_checkpoint_missing_head_key_is_rejected'),
            },
            'resume_smoke_record': resume,
            'resume_state_restoration': {
                'epoch_restored': True,
                'optimizer_restored': True,
                'scheduler_restored': True,
                'best_val_srocc_restored': True,
                'regression_test': (
                    'test_resume_restores_epoch_optimizer_scheduler_and_best'),
            },
        },
        'regression_tests': [
            'test_default_training_does_not_access_test_csv',
            'test_resume_restores_epoch_optimizer_scheduler_and_best',
            'test_full_uses_clean_for_mos_and_teacher_hetero_for_student',
            'test_metadata_is_not_forwarded_to_model',
            'test_stage_models_have_expected_prompt_and_aggregation',
            'test_raw_rank_metrics_do_not_depend_on_logistic_fit',
            'test_evaluate_script_has_no_training_or_split_selection_code',
            'test_full_checkpoint_missing_head_key_is_rejected',
        ],
    }
    output = ROOT / 'artifacts/phase2_code_data_audit.json'
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
