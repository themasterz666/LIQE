import random

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ImageDataset_DQA import ImageDatasetDQA


def make_dataset(tmp_path, grid_size, train=False, heterogeneous=False):
    image_dir = tmp_path / 'images'
    image_dir.mkdir(exist_ok=True)
    pixels = np.zeros((260, 340, 3), dtype=np.uint8)
    pixels[..., 0] = np.arange(340, dtype=np.uint8)[None, :]
    pixels[..., 1] = np.arange(260, dtype=np.uint8)[:, None]
    Image.fromarray(pixels).save(image_dir / 'sample.png')
    csv_file = tmp_path / 'split.csv'
    pd.DataFrame([{
        'Image_Path': 'images/sample.png',
        'MOS': 40.0,
        'Content_ID': 'content-a',
        'Algorithm_ID': 'method-a',
        'Dataset': 'temporary',
    }]).to_csv(csv_file, index=False)
    return ImageDatasetDQA(
        csv_file, tmp_path, 20.0, 60.0, grid_size=grid_size,
        train=train, heterogeneous=heterogeneous)


def test_grid_shapes_and_normalization(tmp_path):
    for grid_size, views in ((2, 5), (3, 10)):
        sample = make_dataset(tmp_path, grid_size)[0]
        assert sample['I'].shape == (views, 3, 224, 224)
        assert sample['coords'].shape == (views, 2)
        assert sample['mos'].item() == 0.5
        assert sample['raw_mos'].item() == 40.0


def test_validation_crops_are_deterministic(tmp_path):
    dataset = make_dataset(tmp_path, 3)
    first = dataset[0]
    random.seed(999)
    second = dataset[0]
    assert torch.equal(first['I'], second['I'])
    assert torch.equal(first['coords'], second['coords'])


def test_heterogeneous_fields_are_train_only(tmp_path):
    clean = make_dataset(tmp_path, 2, train=True, heterogeneous=False)[0]
    assert 'I_hetero' not in clean
    random.seed(1)
    torch.manual_seed(1)
    hetero = make_dataset(
        tmp_path, 2, train=True, heterogeneous=True)[0]
    assert hetero['I_hetero'].shape == (5, 3, 224, 224)
    assert hetero['artifact_label'].shape == (4,)
    assert hetero['artifact_label'].dtype == torch.long
    assert torch.equal(hetero['I'][0], hetero['I_hetero'][0])
