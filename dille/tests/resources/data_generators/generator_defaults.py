from pathlib import Path

SEED = 42

DATA_PATH = Path(__file__).parent.absolute()\
    .joinpath('data')

SAMPLE_SIZE = 10000
FEATURE_COUNT = 100
NUMERIC_MIN = -100
NUMERIC_MAX = 100
MULTICLASS_COUNT = 10
CLASS_IMBALANCE = 0.8
SCALAR = 1000
OFFSET = 1000
