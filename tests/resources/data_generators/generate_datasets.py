from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

import tests.resources.data_generators.generator_defaults as defaults
from tests.resources.data_generators.data_generator_decorator import is_data_generator


@is_data_generator("numeric_uniform_dataset")
def generate_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    df_shape = (defaults.SAMPLE_SIZE, defaults.FEATURE_COUNT)
    data = np.random.uniform(defaults.NUMERIC_MIN, defaults.NUMERIC_MAX, size=df_shape)
    data = np.round(data, 0)
    columns = [f"x{i}" for i in range(defaults.FEATURE_COUNT)]
    df = pd.DataFrame(data, columns=columns)
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("numeric_normal_dataset")
def generate_normal_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    df_shape = (defaults.SAMPLE_SIZE, defaults.FEATURE_COUNT)
    # Values are not rounded, as rounding would make the data discrete and thereby non-normal.
    data = np.random.normal(0, 1, size=df_shape)
    columns = [f"x{i}" for i in range(defaults.FEATURE_COUNT)]
    df = pd.DataFrame(data, columns=columns)
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("numeric_unequally_scaled_dataset")
def generate_uniqually_scaled_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    np.random.seed(defaults.SEED)
    df_shape = (defaults.SAMPLE_SIZE, defaults.FEATURE_COUNT // 2)
    data_small = np.random.uniform(defaults.NUMERIC_MIN, defaults.NUMERIC_MAX, size=df_shape)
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

        key = f"x{i}"
        data[key] = X
        prev_X = X

        X_coef = np.random.random() * 2 - 1
        scale += X_coef
        X_noise = np.random.random() * noise
        if Y is None:
            Y = X_coef * X + np.random.normal(0, X_noise, size=defaults.SAMPLE_SIZE)
        else:
            Y += X_coef * X + np.random.normal(0, X_noise, size=defaults.SAMPLE_SIZE)

    Y /= scale
    data["y"] = Y
    df = pd.DataFrame(data)
    df["y"] = df["y"].apply(lambda x: 1 if x > 0.5 else 0)

    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("spearman_negatively_correlated_data")
def generate_spearman_negatively_correlated_dataframe(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    """
    The dataset of `spearman_correlated_data`, in which every other feature (`x1`, `x3`, ...) is negated. Neighbouring
    features are thus as strongly correlated as in that dataset, but negatively.
    """
    df = generate_spearman_correlated_dataframe(output_path, write_to_file=False)
    negated_columns = [f"x{i}" for i in range(1, defaults.FEATURE_COUNT, 2)]
    df[negated_columns] = -df[negated_columns]
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("numeric_dataset_with_missing_values")
def generate_dataframe_with_missing_values(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    df = generate_dataframe(output_path, write_to_file=False)
    df.loc[0, "x1"] = np.nan
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("mixed_dataset_with_missing_values")
def generate_mixed_dataframe_with_missing_values(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    """
    Numeric columns `x1`..`x3` and categorical columns `color` and `size`. Missing values are in `x1` (rows 0-9),
    `x2` (rows 5-24, partially overlapping with `x1`), and `color` (rows 30-39); `x3` and `size` are complete.
    """
    rng = np.random.default_rng(defaults.SEED)
    numeric_shape = (defaults.SAMPLE_SIZE, 3)
    numeric = np.round(rng.uniform(defaults.NUMERIC_MIN, defaults.NUMERIC_MAX, size=numeric_shape), 0)
    df = pd.DataFrame(numeric, columns=["x1", "x2", "x3"])
    df["color"] = rng.choice(["red", "green", "blue"], size=defaults.SAMPLE_SIZE, p=[0.5, 0.3, 0.2])
    df["size"] = rng.choice(["small", "large"], size=defaults.SAMPLE_SIZE)
    df.loc[0:9, "x1"] = np.nan
    df.loc[5:24, "x2"] = np.nan
    df["color"] = df["color"].astype(object)
    df.loc[30:39, "color"] = np.nan
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df
