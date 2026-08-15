import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from heterogeneous_degradation import heterogeneous_degrade
from heterogeneous_degradation import operations


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])
CANONICAL_COLUMNS = [
    'image_path', 'mos', 'content_id', 'algorithm_id', 'dataset']
COLUMN_ALIASES = {
    'image_path': ('image_path', 'image', 'img', 'filename', 'file_name', 'path'),
    'mos': ('mos', 'score', 'dmos', 'quality_score'),
    'content_id': ('content_id', 'content', 'reference_id', 'ref_id'),
    'algorithm_id': (
        'algorithm_id', 'algorithm', 'method_id', 'method', 'dehazer'),
    'dataset': ('dataset', 'dataset_name', 'database'),
}


def _canonicalize_columns(frame):
    normalized = {
        str(column).strip().lower(): column for column in frame.columns}
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        matches = [normalized[alias] for alias in aliases if alias in normalized]
        if len(matches) > 1:
            raise ValueError(
                f'Ambiguous columns for {canonical}: {matches}')
        if matches:
            rename[matches[0]] = canonical
    return frame.rename(columns=rename)


def _read_annotations(csv_file):
    csv_file = Path(csv_file).resolve()
    frame = _canonicalize_columns(
        pd.read_csv(csv_file, dtype={'content_id': str}))
    if 'image_path' not in frame or 'mos' not in frame:
        raise ValueError(
            f'{csv_file} must contain named image_path and mos columns')

    missing = [column for column in CANONICAL_COLUMNS if column not in frame]
    if missing:
        dataset_dir = (
            csv_file.parent.parent if csv_file.parent.name == 'splits'
            else csv_file.parent)
        metadata_file = dataset_dir / 'metadata.csv'
        if not metadata_file.is_file():
            raise ValueError(
                f'Missing columns {missing}; no same-dataset metadata at '
                f'{metadata_file}')
        metadata = _canonicalize_columns(
            pd.read_csv(metadata_file, dtype={'content_id': str}))
        absent = [column for column in missing if column not in metadata]
        if absent:
            raise ValueError(
                f'Metadata {metadata_file} also lacks columns {absent}')
        supplement = metadata[['image_path', *missing]].copy()
        try:
            frame = frame.merge(
                supplement, on='image_path', how='left', validate='one_to_one')
        except pd.errors.MergeError as error:
            raise ValueError(
                'Metadata merge on image_path is not one-to-one') from error

    frame = frame[CANONICAL_COLUMNS].copy()
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f'Missing annotation values in columns: {bad}')
    if frame['image_path'].duplicated().any():
        raise ValueError('Duplicate image_path entries are not allowed')
    frame['image_path'] = frame['image_path'].astype(str)
    frame['mos'] = pd.to_numeric(frame['mos'], errors='raise')
    for column in ('content_id', 'algorithm_id', 'dataset'):
        frame[column] = frame[column].astype(str)
    return frame


def _resize_short_side(image, minimum=224):
    width, height = image.size
    short = min(width, height)
    if short >= minimum:
        return image
    scale = minimum / short
    size = (max(minimum, round(width * scale)),
            max(minimum, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _axis_positions(length, grid_size, train):
    maximum = max(0, length - 224)
    base = np.linspace(0, maximum, grid_size)
    if train and maximum > 0:
        spacing = maximum / max(1, grid_size - 1)
        jitter = 0.2 * spacing
        base = [
            min(maximum, max(0, value + random.uniform(-jitter, jitter)))
            for value in base]
    return [int(round(value)) for value in base]


def _normalize(views):
    mean = CLIP_MEAN.to(views).view(1, 3, 1, 1)
    std = CLIP_STD.to(views).view(1, 3, 1, 1)
    return (views - mean) / std


class ImageDatasetDQA(Dataset):
    def __init__(self, csv_file, img_dir, mos_min, mos_max, grid_size=3,
                 train=False, heterogeneous=False, return_clean_raw=False):
        if grid_size not in (2, 3):
            raise ValueError('grid_size must be 2 or 3')
        if mos_max <= mos_min:
            raise ValueError('mos_max must be greater than mos_min')
        if heterogeneous and not train:
            raise ValueError('heterogeneous augmentation is train-only')
        self.csv_file = str(Path(csv_file).resolve())
        self.img_dir = Path(img_dir).resolve()
        self.data = _read_annotations(csv_file)
        self.mos_min = float(mos_min)
        self.mos_max = float(mos_max)
        self.grid_size = grid_size
        self.train = bool(train)
        self.heterogeneous = bool(heterogeneous)
        self.return_clean_raw = bool(return_clean_raw)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = Path(row['image_path'])
        if not image_path.is_absolute():
            image_path = self.img_dir / image_path
        try:
            with Image.open(image_path) as source:
                image = source.convert('RGB')
        except Exception as error:
            raise RuntimeError(f'Failed to decode image: {image_path}') from error

        image = _resize_short_side(image)
        if self.train and random.random() < 0.5:
            image = ImageOps.mirror(image)
        width, height = image.size

        global_view = ImageOps.fit(
            image, (224, 224), method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5))
        clean_views = [TF.pil_to_tensor(global_view).float().div(255)]
        coords = [[0.5, 0.5]]
        x_positions = _axis_positions(width, self.grid_size, self.train)
        y_positions = _axis_positions(height, self.grid_size, self.train)
        for top in y_positions:
            for left in x_positions:
                patch = image.crop((left, top, left + 224, top + 224))
                clean_views.append(TF.pil_to_tensor(patch).float().div(255))
                coords.append([
                    (left + 112) / width,
                    (top + 112) / height,
                ])

        clean = torch.stack(clean_views)
        sample = {
            'I': _normalize(clean),
            'coords': torch.tensor(coords, dtype=torch.float32),
            'mos': torch.tensor(
                (float(row['mos']) - self.mos_min)
                / (self.mos_max - self.mos_min), dtype=torch.float32),
            'raw_mos': torch.tensor(float(row['mos']), dtype=torch.float32),
            'image_path': str(image_path),
            'content_id': str(row['content_id']),
            'algorithm_id': str(row['algorithm_id']),
            'dataset': str(row['dataset']),
        }
        if self.return_clean_raw:
            sample['I_clean_raw'] = clean
        if self.train and self.heterogeneous:
            degraded, labels = heterogeneous_degrade(clean[1:])
            sample['I_hetero'] = _normalize(
                torch.cat([clean[:1], degraded], dim=0))
            sample['artifact_label'] = labels.long()
        return sample


def _seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_dqa_dataset(csv_file, img_dir, mos_min, mos_max, grid_size=3,
                    train=False, heterogeneous=False, batch_size=8,
                    num_workers=4, seed=0, pin_memory=False):
    dataset = ImageDatasetDQA(
        csv_file, img_dir, mos_min, mos_max, grid_size=grid_size,
        train=train, heterogeneous=heterogeneous)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train,
        num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=_seed_worker, generator=generator,
        persistent_workers=num_workers > 0)


# Backward-compatible import name for experiment scripts.
ImageDataset_DQA = ImageDatasetDQA


def calibration_content_split(csv_file, seed=20, train_fraction=0.8):
    frame = _read_annotations(csv_file)
    contents = sorted(frame['content_id'].unique().tolist())
    generator = np.random.default_rng(seed)
    generator.shuffle(contents)
    boundary = max(1, min(len(contents) - 1, int(len(contents) * train_fraction)))
    return set(contents[:boundary]), set(contents[boundary:])


class LocalCalibrationDataset(Dataset):
    """Synthetic artifact calibration data drawn only from a DQA train split."""

    def __init__(self, csv_file, img_dir, mos_min, mos_max, content_ids,
                 grid_size=2, train=True, deterministic=False,
                 instances_per_sample=1):
        self.base = ImageDatasetDQA(
            csv_file, img_dir, mos_min, mos_max, grid_size=grid_size,
            train=train, heterogeneous=False, return_clean_raw=True)
        self.base.data = self.base.data[
            self.base.data['content_id'].isin({str(value) for value in content_ids})
        ].reset_index(drop=True)
        self.deterministic = bool(deterministic)
        self.instances_per_sample = int(instances_per_sample)

    def __len__(self):
        return len(self.base) * self.instances_per_sample

    def __getitem__(self, index):
        base_index = index // self.instances_per_sample
        variant = index % self.instances_per_sample
        if self.deterministic:
            random_state = random.getstate()
            torch_state = torch.random.get_rng_state()
            random.seed(20_000 + index)
            torch.manual_seed(20_000 + index)
        try:
            sample = self.base[base_index]
            raw_local = sample.pop('I_clean_raw')[1:]
            if self.deterministic:
                labels = (torch.arange(raw_local.size(0)) + base_index + variant) % 7
                severity = 0.25 + 0.25 * variant
                degraded = torch.stack([
                    operations[label.item()](patch, severity)
                    for patch, label in zip(raw_local, labels)])
            else:
                degraded, labels = heterogeneous_degrade(raw_local)
            sample['local_views'] = _normalize(degraded)
            sample['artifact_label'] = labels.long()
            return sample
        finally:
            if self.deterministic:
                random.setstate(random_state)
                torch.random.set_rng_state(torch_state)


def set_calibration_dataset(csv_file, img_dir, mos_min, mos_max, content_ids,
                            grid_size=2, train=True, deterministic=False,
                            batch_size=8, num_workers=4, seed=20,
                            pin_memory=False, instances_per_sample=1):
    dataset = LocalCalibrationDataset(
        csv_file, img_dir, mos_min, mos_max, content_ids,
        grid_size=grid_size, train=train, deterministic=deterministic,
        instances_per_sample=instances_per_sample)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=_seed_worker, generator=generator,
        persistent_workers=num_workers > 0)
