#!/usr/bin/env python
"""Capture formal A1/A2 facts before introducing the residual A2R stage."""
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / (
    'artifacts/formal_selection_handoff_20260815_163251/'
    'formal_selection_report.json')
ENVIRONMENT = ROOT / (
    'artifacts/formal_selection_handoff_20260815_163251/environment.txt')


def best_epoch(history):
    valid = [
        item for item in history
        if item.get('val_raw_srocc') is not None]
    best = max(valid, key=lambda item: item['val_raw_srocc'])
    return {
        'epoch': best['epoch'],
        'val_raw_srocc': best['val_raw_srocc'],
    }


def main():
    handoff = json.loads(REPORT.read_text(encoding='utf-8'))
    runs = {
        run['config.json']['stage']: run
        for run in handoff['runs']}
    histories = {
        stage: run['history.json'] for stage, run in runs.items()}
    environment = ENVIRONMENT.read_text(encoding='utf-8')
    train_source = (ROOT / 'train_hetero_dqa.py').read_text()
    hetero_source = (ROOT / 'HeteroLIQE.py').read_text()

    report = {
        'scope': {
            'test_csv_opened': False,
            'test_inference_run': False,
            'source_report': str(REPORT),
        },
        'formal_runs': {
            stage: {
                'config': run['config.json'],
                'normalization': run['normalization.json'],
                'history': histories[stage],
                'best': best_epoch(histories[stage]),
                'checkpoint_sha256': {
                    Path(item['path']).name: item['sha256']
                    for item in run['checkpoints']},
            }
            for stage, run in runs.items()},
        'view_and_logit_protocol': {
            'grid_size': 2,
            'view_count': 5,
            'global_view_included': True,
            'b1_mean_object': 'general prompt patch-level pre-softmax logits',
            'a1_mean_object': (
                'dehaze joint quality x artifact patch-level pre-softmax logits'),
            'a2_mean_object': (
                'none; current A2 produces joint logits from a fused global/'
                'local/std feature, not a mean of A1 joint logits'),
            'evidence': {
                'mean_wrapper': (
                    'view_logits.view(batch_size, num_view, len(qualitys), '
                    'len(artifacts)).mean(1)' in hetero_source),
                'a2_global_fusion': (
                    'fused_feature, region_weights = self.aggregator('
                    in hetero_source),
            },
        },
        'loss_protocol': {
            'b1': {
                'mos': 'Huber/SmoothL1 only',
                'rank_weight': 0.0,
                'local_weight': 0.0,
                'relation_weight': 0.0,
            },
            'a1': {
                'mos': 'Huber/SmoothL1 only',
                'rank_weight': 0.0,
                'local_weight': 0.0,
                'relation_weight': 0.0,
            },
            'a2': {
                'mos': 'Huber/SmoothL1 plus ranking',
                'rank_weight': runs['a2']['config.json']['rank_weight'],
                'local_weight': runs['a2']['config.json']['local_weight'],
                'relation_weight': runs['a2']['config.json']['relation_weight'],
                'local_and_relation_active': False,
                'ranking_is_a_confounded_difference_from_a1': True,
            },
            'a2r_first_run': {
                'mos': 'Huber/SmoothL1 only',
                'rank_weight': 0.0,
                'local_weight': 0.0,
                'relation_weight': 0.0,
                'heterogeneous_augmentation': False,
            },
        },
        'a2_parameter_and_optimizer_facts': {
            'added_modules': [
                'SpatialHeterogeneousAggregator',
                'score_residual',
            ],
            'linear_initialization': (
                'PyTorch nn.Linear default: Kaiming uniform weight and '
                'uniform bias bounded by fan-in'),
            'layer_norm_initialization': 'weight=1, bias=0',
            'optimizer_groups': {
                'backbone': {
                    'lr': runs['a2']['config.json']['lr_backbone'],
                    'weight_decay': 0.001,
                },
                'head': {
                    'lr': runs['a2']['config.json']['lr_head'],
                    'weight_decay': 0.001,
                },
            },
            'steps_per_epoch': 36,
            'best_epoch': best_epoch(histories['a2']),
        },
        'runtime_environment': {
            'environment_file': str(ENVIRONMENT),
            'cuda_available': 'cuda_available: True' in environment,
            'gpu': (
                'NVIDIA GeForce RTX 5080'
                if 'NVIDIA GeForce RTX 5080' in environment else None),
            'actual_training_device': {
                stage: runs[stage]['config.json']['device']
                for stage in ('b1', 'a1', 'a2')},
        },
        'a1_a2_curves': {
            'a1': histories['a1'],
            'a2': histories['a2'],
        },
        'a2r_comparability_contract': {
            'same_ordered_views_as_a1': True,
            'base_is_a1_joint_logits_mean': True,
            'delta_logits_zero_at_initialization': True,
            'base_loss_matches_a1': True,
        },
    }
    output = ROOT / 'artifacts/phase3_a2r/pre_audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({
        'output': str(output),
        'a1_best': report['formal_runs']['a1']['best'],
        'a2_best': report['formal_runs']['a2']['best'],
        'test_csv_opened': False,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
