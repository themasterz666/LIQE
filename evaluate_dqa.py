import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from HeteroLIQE import A2RLIQE, HeteroLIQE, MeanPromptDQA
from ImageDataset_DQA import set_dqa_dataset
from dqa_metrics import compute_dqa_metrics


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--normalization', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--stage', choices=('b1', 'a1', 'a2', 'a2r', 'full'))
    parser.add_argument('--grid-size', type=int, choices=(2, 3), default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--split', default='test')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def infer_stage(checkpoint, requested):
    if requested:
        return requested
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get('config'), dict):
        return payload['config'].get('stage', 'b1')
    return 'b1'


def main():
    args = parse_args()
    device = torch.device(
        args.device if not args.device.startswith('cuda')
        or torch.cuda.is_available() else 'cpu')
    stage = infer_stage(args.checkpoint, args.stage)
    normalization = json.loads(Path(args.normalization).read_text())
    if stage == 'b1':
        model = MeanPromptDQA(device, 'general', args.checkpoint)
    elif stage == 'a1':
        model = MeanPromptDQA(device, 'dehaze', args.checkpoint)
    elif stage == 'a2r':
        model = A2RLIQE(device, args.checkpoint)
    else:
        model = HeteroLIQE(device, args.checkpoint)
    model = model.to(device).eval()
    loader = set_dqa_dataset(
        args.csv, args.image_root, normalization['mos_min'],
        normalization['mos_max'], grid_size=args.grid_size, train=False,
        heterogeneous=False, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=0,
        pin_memory=device.type == 'cuda')

    rows = []
    scale = normalization['mos_max'] - normalization['mos_min']
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch['I'].to(device), batch['coords'].to(device))
            predictions = (
                output['quality'].float().cpu().numpy() * scale
                + normalization['mos_min'])
            for index, prediction in enumerate(predictions):
                rows.append({
                    'image_path': batch['image_path'][index],
                    'raw_mos': float(batch['raw_mos'][index]),
                    'prediction': float(prediction),
                    'content_id': batch['content_id'][index],
                    'algorithm_id': batch['algorithm_id'][index],
                    'dataset': batch['dataset'][index],
                    'split': args.split,
                    'checkpoint': str(Path(args.checkpoint).resolve()),
                })
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'predictions.csv', index=False)
    metrics = compute_dqa_metrics(frame['raw_mos'], frame['prediction'])
    metrics.update({
        'stage': stage,
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': sha256(args.checkpoint),
    })
    (output / 'metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True, allow_nan=True) + '\n')
    print(json.dumps(metrics, indent=2, allow_nan=True))


if __name__ == '__main__':
    main()
