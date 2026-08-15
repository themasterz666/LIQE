import json
import subprocess
import sys

import pandas as pd


def write_predictions(path, prediction):
    pd.DataFrame({
        'image_path': ['a.png', 'b.png', 'c.png', 'd.png', 'e.png'],
        'raw_mos': [1.0, 2.0, 3.0, 4.0, 5.0],
        'content_id': ['a', 'b', 'c', 'd', 'e'],
        'prediction': prediction,
    }).to_csv(path, index=False)


def test_paired_bootstrap_audits_order_and_writes_fixed_seed_result(tmp_path):
    a1 = tmp_path / 'a1.csv'
    a2r = tmp_path / 'a2r.csv'
    output = tmp_path / 'bootstrap.json'
    write_predictions(a1, [1, 2, 3, 5, 4])
    write_predictions(a2r, [1, 2, 3, 4, 5])
    subprocess.run([
        sys.executable, 'scripts/paired_val_bootstrap.py',
        '--a1-csv', str(a1), '--a2r-csv', str(a2r),
        '--output', str(output), '--seed', '20', '--samples', '10000',
    ], check=True, capture_output=True, text=True)
    report = json.loads(output.read_text())
    assert report['test_accessed'] is False
    assert report['csv_audit'] == {
        'same_length': True,
        'same_image_path_order': True,
        'same_raw_mos_order': True,
        'same_content_id_order': True,
        'rows': 5,
    }
    assert report['raw_srocc_difference_a2r_minus_a1'] > 0
    assert report['bootstrap']['samples'] == 10000
