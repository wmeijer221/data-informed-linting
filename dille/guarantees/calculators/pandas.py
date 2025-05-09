import pandas as pd
from typing import Sequence

from dille.guarantees.guarantee_context import GuaranteeContext

from dille.guarantees.guarantee_context import GuaranteeContext
from dille.util.astroid_utils import build_kwargs

# TODO: Add column names to the output properties, add nan to the properties.
# TODO: Figure out how much of this actually needs to be precomputed...
# A better solution would be to calculate them on-demand instead.
# Why would we not just apply the function to the sampled data? This should work
# for basic preprocessing steps like get_dummies.


def calculate_get_dummies_output_shape(context: GuaranteeContext) -> Sequence:
    my_label_key = context.guarantee.variables["dataset"]
    my_kwargs = build_kwargs(context.evaluated_ast_node, context.guarantee.parameters)
    my_labels_name = my_kwargs[my_label_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties

    # NOTE: The column output of get_dummies first outputs the non-addressed columns,
    # and then the processed specified columns handled in the order in which they are
    # specified in the `columns` argument.
    my_columns = my_properties.get_or_calculate(
        key_suffix="columns", calculate=pd.DataFrame.columns, self=my_data.dataset
    ).value
    uses_column_subset = "columns" in my_kwargs and my_kwargs["columns"] is not None
    if uses_column_subset:
        addressed_columns = my_kwargs["columns"]
        # TODO: We make a VERY strong assumption about the `columns` entry being an astroid object here.
        # This will not last when we handle kwargs better in the future.
        addressed_columns = [ele.value for ele in addressed_columns.elts]
        copied_columns = [col for col in my_columns if col not in addressed_columns]
    else:
        addressed_columns = my_columns
        copied_columns = []

    chain = [
        (pd.DataFrame.loc, [my_data.dataset], {}),
        (
            # HACK: We shouldn't use a private class here, but there's no real alternative.
            pd.core.indexing._LocIndexer.__getitem__,
            [(slice(None), addressed_columns)],
            {},
        ),
        pd.DataFrame.nunique,
    ]
    # TODO: We don't actually want to cache this value as it describes the output not the input data.
    # This is why we don't specify a useful key_suffix.
    my_unique_values = my_properties.get_or_calculate_from_chain(key_suffix=None, calculate_chain=chain).value

    my_shape = my_properties.get_or_calculate(
        key_suffix="shape", calculate=pd.DataFrame.shape, self=my_data.dataset
    ).value

    columns = my_unique_values.sum() + len(copied_columns)
    output_shape = (my_shape[0], columns)

    return output_shape


def calculate_get_dummies_output_nunique(context: GuaranteeContext) -> Sequence:
    # TODO: The bulk of this method is a copy of calculate_get_dummies_output_shape.
    my_label_key = context.guarantee.variables["dataset"]
    my_kwargs = build_kwargs(context.evaluated_ast_node, context.guarantee.parameters)
    my_labels_name = my_kwargs[my_label_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties

    # NOTE: The column output of get_dummies first outputs the non-addressed columns,
    # and then the processed specified columns handled in the order in which they are
    # specified in the `columns` argument.
    my_columns = my_properties.get_or_calculate(
        key_suffix="columns", calculate=pd.DataFrame.columns, self=my_data.dataset
    ).value
    uses_column_subset = "columns" in my_kwargs and my_kwargs["columns"] is not None
    if uses_column_subset:
        addressed_columns = my_kwargs["columns"]
        # TODO: We make a VERY strong assumption about the `columns` entry being an astroid object here.
        # This will not last when we handle kwargs better in the future.
        addressed_columns = [ele.value for ele in addressed_columns.elts]
        copied_columns = [col for col in my_columns if col not in addressed_columns]
    else:
        addressed_columns = my_columns
        copied_columns = []

    chain = [
        (pd.DataFrame.loc, [my_data.dataset], {}),
        (
            # HACK: We shouldn't use a private class here, but there's no real alternative.
            pd.core.indexing._LocIndexer.__getitem__,
            [(slice(None), addressed_columns)],
            {},
        ),
        pd.DataFrame.nunique,
    ]
    # TODO: We don't actually want to cache this value as it describes the output not the input data.
    # This is why we don't specify a useful key_suffix.
    my_unique_values = my_properties.get_or_calculate_from_chain(key_suffix=None, calculate_chain=chain).value

    nunique = list()

    dummies = my_unique_values.sum()
    for col in copied_columns:
        nunique.append(my_unique_values[col])
    for _ in range(dummies):
        nunique.append(2)

    return nunique
