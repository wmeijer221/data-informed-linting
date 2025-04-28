from scipy import stats

from dille.tracing.data_tracer import Data


def calculate_anderson_for_all_columns(*, data: Data, dist: str):
    """
    Executes `scipy.stats.anderson` on all columns of
    the dataset and caches the intermediary results.
    """
    all_stats = dict()

    df_columns = data.properties.get_or_calculate(key_suffix="columns", calculate=data.dataset.columns).value
    for column in df_columns:
        sub_df = data.dataset[column]
        col_stats = data.properties.get_or_calculate(
            key_suffix=f"anderson_{dist}_{column}", calculate=stats.anderson, x=sub_df, dist=dist
        ).value

        all_stats[column] = col_stats

    return all_stats


def get_pvalue_from_anderson_results(anderson_results) -> float:
    """Returns the pvalue corresponding to the Anderson results."""
    stat = anderson_results.statistic
    best_pvalue = 100
    for thresh, pvalue in zip(anderson_results.critical_values, anderson_results.significance_level):
        if stat < thresh:
            break
        best_pvalue = pvalue
    best_pvalue /= 100
    return best_pvalue
