import pandas
from sklearn.preprocessing import LabelEncoder


def preprocess_for_numerical_operation(shadow_series: pandas.Series) -> pandas.Series:
    shadow_series = shadow_series.dropna()
    shadow_numeric = pandas.to_numeric(shadow_series, errors="coerce")
    is_parseable_to_numeric = ~shadow_numeric.isna().all()
    if not is_parseable_to_numeric:
        label_encoder = LabelEncoder()
        shadow_numeric = label_encoder.fit_transform(shadow_series)
        shadow_numeric = pandas.Series(shadow_numeric)
    return shadow_numeric
