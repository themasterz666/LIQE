# CPU Smoke Results (Test Exposed)

This directory preserves the first CPU end-to-end smoke runs only.

The B0, B1, A1, and A2 runs evaluated the SHRQ-Regular test split while the
pipeline was still being validated. The test split is therefore exposed.
These metrics must not be used for architecture selection, hyperparameter
selection, ablation conclusions, or any paper result table.

The files are retained solely as evidence that environment setup, data loading,
training, checkpoint writing/restoration, prediction export, and metric code ran
end to end. Large `.pt` checkpoints remain on disk but are excluded from Git.

See `PROTOCOL_NOTE.md` for the exact commands and metrics.
