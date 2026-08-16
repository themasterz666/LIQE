"""Deterministic one-content-per-batch sampling for PairRank experiments."""

import hashlib
import json
from collections import OrderedDict

import numpy as np
from torch.utils.data import Sampler


REQUIRED_COLUMNS = ('image_path', 'content_id', 'algorithm_id')


def _canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(',', ':'), ensure_ascii=True
    ).encode('utf-8')


def manifest_sha256(manifest):
    return hashlib.sha256(_canonical_bytes(manifest)).hexdigest()


class ContentGroupedBatchSampler(Sampler):
    """Yield every image once, grouped into one complete content per batch."""

    def __init__(self, frame, seed=20, expected_group_size=8):
        missing = [column for column in REQUIRED_COLUMNS if column not in frame]
        if missing:
            raise ValueError(f'Grouped sampler missing columns: {missing}')
        self.seed = int(seed)
        self.expected_group_size = int(expected_group_size)
        self.epoch = 0
        self.groups = OrderedDict()
        for content_id in sorted(frame['content_id'].astype(str).unique()):
            group = frame.loc[
                frame['content_id'].astype(str) == content_id].copy()
            if len(group) != self.expected_group_size:
                raise ValueError(
                    f'content {content_id!r} has {len(group)} rows; expected '
                    f'{self.expected_group_size}')
            if group['image_path'].astype(str).duplicated().any():
                raise ValueError(f'duplicate image_path in content {content_id!r}')
            if group['algorithm_id'].astype(str).duplicated().any():
                raise ValueError(f'duplicate algorithm_id in content {content_id!r}')
            group = group.assign(
                _algorithm=group['algorithm_id'].astype(str),
                _image=group['image_path'].astype(str),
            ).sort_values(['_algorithm', '_image'], kind='stable')
            self.groups[content_id] = group.index.astype(int).tolist()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def batches_for_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + int(epoch))
        content_ids = list(self.groups)
        content_order = rng.permutation(len(content_ids)).tolist()
        batches = []
        for position in content_order:
            content_id = content_ids[position]
            stable_indices = self.groups[content_id]
            permutation = rng.permutation(len(stable_indices)).tolist()
            batches.append([stable_indices[index] for index in permutation])
        return batches

    def __iter__(self):
        yield from self.batches_for_epoch(self.epoch)

    def __len__(self):
        return len(self.groups)

    def build_manifest(self, frame, epochs):
        rows = frame.reset_index(drop=True)
        epoch_records = []
        for epoch in range(int(epochs)):
            batches = []
            for indices in self.batches_for_epoch(epoch):
                batch = rows.iloc[indices]
                batches.append({
                    'content_id': str(batch['content_id'].iloc[0]),
                    'indices': [int(index) for index in indices],
                    'image_path': batch['image_path'].astype(str).tolist(),
                    'algorithm_id': batch['algorithm_id'].astype(str).tolist(),
                })
            epoch_records.append({'epoch': epoch, 'batches': batches})
        manifest = {
            'schema_version': 1,
            'seed': self.seed,
            'epochs': int(epochs),
            'expected_group_size': self.expected_group_size,
            'row_count': int(len(rows)),
            'content_count': int(len(self.groups)),
            'steps_per_epoch': int(len(self)),
            'image_presentations_per_epoch': int(
                sum(len(values) for values in self.groups.values())),
            'epoch_manifests': epoch_records,
            'test_accessed': False,
            'val_accessed': False,
        }
        return manifest
