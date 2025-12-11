# Dummy Data Files

This directory contains sample CSV files for local pipeline testing:

## Files:
- `training_data.csv`: 10 sample training records with 20 features + target
- `test_data.csv`: 5 sample test records with 20 features + target

## Format:
- **Features**: `feature_0` through `feature_19` (numerical values)
- **Target**: Binary classification (0 or 1)
- **File format**: CSV with header row

## Usage:
These files match the structure expected by your `local.yaml` config for local pipeline testing. The actual local pipeline mode generates its own synthetic data, but these files can be used for data loading/preprocessing experiments.

To generate larger datasets, run:
```python
from sklearn.datasets import make_classification
import pandas as pd

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
df['target'] = y
df.to_csv('larger_dataset.csv', index=False)
```
this is just to showcase a pipeline in run_pipeline.py
dummy data is generated using sklearn make_classification