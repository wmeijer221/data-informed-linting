from numbers import Number
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.util.astroid.call_interface import extract_call_arguments_from_node


def _get_feature_range(context: GuaranteeCalculationContext) -> Number:
    constr = context.call_tracer.get_constructor_of(context.call_node)
    kwargs = extract_call_arguments_from_node(constr)
    feature_range = kwargs.get_const('feature_range')
    return feature_range


def point_is_minmax_transform(context: GuaranteeCalculationContext) -> Number:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    f_min, f_max = context.property_helper.get_many_properties_unsafe(
        fit_data, ['min', 'max'], context.target_column)
    delta = f_max - f_min
    if delta != 0:
        transform_prop = context.property_helper.get_property_unsafe(
            transform_data, context.property_name, context.target_column)
        scaled_prop = (transform_prop - f_min) / delta
    else:
        scaled_prop = 0

    _mn, _mx = _get_feature_range(context)
    scaled_prop = _mn + scaled_prop * (_mx - _mn)

    return scaled_prop


def l2_minmax_transform(context: GuaranteeCalculationContext) -> Number:
    fit_data = get_target_from_previous_or_self(context)
    f_min, f_max = context.property_helper.get_many_properties_unsafe(
        fit_data, ['min', 'max'], context.target_column)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    t_l2, t_row_count, t_sum = context.property_helper.get_many_properties_unsafe(
        transform_data, ['l2_norm', 'row_count', 'sum'], context.target_column)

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

    sum_sq = (
        alpha**2 * l2_b**2
        + 2 * alpha * beta * sum_b
        + n_b * beta**2
    )
    new_l2 = numpy.sqrt(sum_sq)
    return new_l2
