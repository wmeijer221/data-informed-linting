from scipy import stats

from dille.tracing.data_tracer import Data


def calculate_shapiro_for_all_columns(*, data: Data, **kwargs):
    """
    Executes `scipy.stats.anderson` on all columns of
    the dataset and caches the intermediary results.
    """
    all_stats = dict()

    df_columns = data.properties.get_or_calculate(key_suffix="columns", calculate=data.dataset.columns).value
    for column in df_columns:
        sub_df = data.dataset[column]
        col_stats = data.properties.get_or_calculate(
            key_suffix=f"shapiro_{column}", calculate=stats.shapiro, x=sub_df, **kwargs
        ).value

        all_stats[column] = col_stats

    return all_stats
