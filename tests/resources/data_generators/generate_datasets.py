from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit  # Sigmoid function

from tests.resources.data_generators.data_generator_decorator import is_data_generator
import tests.resources.data_generators.generator_defaults as defaults


@is_data_generator("numeric_uniform_dataset")
def generate_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    df_shape = (defaults.SAMPLE_SIZE, defaults.FEATURE_COUNT)
    data = np.random.uniform(defaults.NUMERIC_MIN,
                             defaults.NUMERIC_MAX, size=df_shape)
    data = np.round(data, 0)
    columns = [f"x{i}" for i in range(defaults.FEATURE_COUNT)]
    df = pd.DataFrame(data, columns=columns)
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("numeric_unequally_scaled_dataset")
def generate_uniqually_scaled_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    df_shape = (defaults.SAMPLE_SIZE, defaults.FEATURE_COUNT // 2)
    data_small = np.random.uniform(
        defaults.NUMERIC_MIN, defaults.NUMERIC_MAX, size=df_shape)
    data_small = np.round(data_small, 0)
    data_big_min = defaults.NUMERIC_MIN * defaults.SCALAR + defaults.OFFSET
    data_big_max = defaults.NUMERIC_MAX * defaults.SCALAR + defaults.OFFSET
    data_big = np.random.uniform(data_big_min, data_big_max, size=df_shape)
    data_big = np.round(data_big, 0)
    data = np.concatenate([data_small, data_big], axis=1)
    columns = [f"x{i}" for i in range(data.shape[1])]
    df = pd.DataFrame(data, columns=columns)
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("spearman_correlated_data")
def generate_spearman_correlated_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    data = dict()
    Y = None
    prev_X = None
    scale = 0
    noise = 0.3

    for i in range(defaults.FEATURE_COUNT):
        if prev_X is None:
            X = np.linspace(0, 1, defaults.SAMPLE_SIZE)
        else:
            X = deepcopy(prev_X)

        X_noise = np.random.random() * noise
        X += np.random.normal(0, X_noise, size=defaults.SAMPLE_SIZE)

        # Scale the data to [0, 1]
        mn = X.min()
        mx = X.max()
        X = (X - mn) / (mx - mn)

        key = f'x{i}'
        data[key] = X
        prev_X = X

        X_coef = np.random.random() * 2 - 1
        scale += X_coef
        X_noise = np.random.random() * noise
        if Y is None:
            Y = X_coef * X + \
                np.random.normal(0, X_noise, size=defaults.SAMPLE_SIZE)
        else:
            Y += X_coef * X + \
                np.random.normal(0, X_noise, size=defaults.SAMPLE_SIZE)

    Y /= scale
    data['y'] = Y
    df = pd.DataFrame(data)
    df['y'] = df['y'].apply(lambda x: 1 if x > 0.5 else 0)
    
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df
