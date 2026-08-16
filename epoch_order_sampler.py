"""Canonical deterministic epoch-wise shuffled batch order."""

import hashlib
import json

import numpy as np
from torch.utils.data import Sampler


def manifest_sha256(manifest):
    encoded = json.dumps(
        manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=True
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class EpochShuffleBatchSampler(Sampler):
    def __init__(self, row_count, batch_size=8, seed=20):
        self.row_count = int(row_count)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        if self.row_count <= 0 or self.batch_size <= 0:
            raise ValueError('row_count and batch_size must be positive')

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def batches_for_epoch(self, epoch):
        indices = np.random.default_rng(
            self.seed + int(epoch)).permutation(self.row_count).tolist()
        return [indices[start:start + self.batch_size]
                for start in range(0, self.row_count, self.batch_size)]

    def __iter__(self):
        yield from self.batches_for_epoch(self.epoch)

    def __len__(self):
        return (self.row_count + self.batch_size - 1) // self.batch_size

    def build_manifest(self, frame, epochs):
        frame = frame.reset_index(drop=True)
        epoch_records = []
        for epoch in range(int(epochs)):
            batches = []
            for indices in self.batches_for_epoch(epoch):
                batches.append({
                    'indices': [int(index) for index in indices],
                    'image_path': frame.iloc[indices][
                        'image_path'].astype(str).tolist(),
                })
            epoch_records.append({'epoch': epoch, 'batches': batches})
        return {
            'schema_version': 1,
            'seed': self.seed,
            'epochs': int(epochs),
            'batch_size': self.batch_size,
            'row_count': self.row_count,
            'steps_per_epoch': len(self),
            'image_presentations_per_epoch': self.row_count,
            'epoch_manifests': epoch_records,
            'split': 'train',
            'test_accessed': False,
        }
