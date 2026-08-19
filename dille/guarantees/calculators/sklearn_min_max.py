from numbers import Number

import astroid.nodes as nodes
import numpy

from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self


def _get_feature_range(context: GuaranteeCalculationContext) -> Number:
    constr = context.call_tracer.get_constructor_of(context.node)
    kwargs = build_enriched_kwargs_from_call(constr, context.data_tracer)
    feature_range = kwargs.get_const("feature_range")
    return feature_range


def point_is_minmax_transform(context: GuaranteeCalculationContext) -> Number:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    f_min, f_max = context.property_resolver.get_properties(
        node=fit_data, properties=["min", "max"], column_name=context.target_column
    )
    delta = f_max - f_min
    if delta != 0:
        transform_prop = context.property_resolver.get_properties(
            node=transform_data, properties=context.property_name, column_name=context.target_column
        )
        scaled_prop = (transform_prop - f_min) / delta
    else:
        scaled_prop = 0

    _mn, _mx = _get_feature_range(context)
    scaled_prop = _mn + scaled_prop * (_mx - _mn)

    return scaled_prop


def l2_minmax_transform(context: GuaranteeCalculationContext) -> Number:
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    f_min, f_max = context.property_resolver.get_properties(
        node=fit_data, properties=["min", "max"], column_name=context.target_column
    )
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    t_l2, t_row_count, t_sum = context.property_resolver.get_properties(
        node=transform_data, properties=["l2_norm", "row_count", "sum"], column_name=context.target_column
    )

    a, b = _get_feature_range(context)

    new_l2 = _transformed_l2_norm(t_l2, t_sum, t_row_count, f_min, f_max, a, b)

    return new_l2


def _transformed_l2_norm(l2_b, sum_b, n_b, min_a, max_a, a, b):
    """
    Compute the new L2 norm of dataset B after applying:
    - min-max scaling using dataset A's min and max
    - scaling to [a,b]

    Parameters:
    - l2_b: original L2 norm of dataset B
    - sum_b: sum of dataset B
    - n_b: number of samples in dataset B
    - min_a, max_a: min and max from dataset A
    - a, b: target scaling range
    """
    range_A = max_a - min_a
    if range_A == 0:
        # This case makes the metric undefined, but MinMaxScaler
        # just sets the value to the minimum.
        new_l2 = abs(a) * numpy.sqrt(n_b)
        return new_l2

    alpha = (b - a) / range_A
    beta = a - alpha * min_a

    sum_sq = alpha**2 * l2_b**2 + 2 * alpha * beta * sum_b + n_b * beta**2
    new_l2 = numpy.sqrt(sum_sq)
    return new_l2
