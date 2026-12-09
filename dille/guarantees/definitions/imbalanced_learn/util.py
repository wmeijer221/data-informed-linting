"""
Shared logic of imbalanced-learn samplers: resolving their `X` and `y` inputs, and calculating the class counts that
`sampling_strategy` produces. The latter mirrors `imblearn.utils.check_sampling_strategy`, which counts classes with
`numpy.unique`; ties between classes are therefore broken by the sorted order of the labels.
"""

from numbers import Real
from typing import Any, Literal, TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.function_interface import get_function_interface
from dille.astroid_tools.kwargs.kwargs import build_kwargs_from_call
from dille.astroid_tools.kwargs.util import get_literal
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    IndexLineage,
    NoIndex,
    TrackedIndex,
    Unknown,
    resolve_index_lineage,
)
from dille.guarantees.calculators.index_lineage_helpers import get_fresh_range
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.util.check_type import check_type
from dille.util.importing.dynamic_imports import import_method

SamplingType: TypeAlias = Literal["over-sampling", "under-sampling"]

_DATA_PARAMETER = "X"
_LABELS_PARAMETER = "y"
# The parameters of the inputs that correspond to the outputs, which must be unpacked into `X` and `y`.
_SAMPLER_INPUT_PARAMETERS = (_DATA_PARAMETER, _LABELS_PARAMETER)
_LABELS_OUTPUT_IDX = _SAMPLER_INPUT_PARAMETERS.index(_LABELS_PARAMETER)
_LEGACY_METHOD = ".fit_sample"
_RESAMPLE_METHOD = ".fit_resample"
# String strategies, mapped to the classes they target for each sampling type.
_TARGETED_CLASSES = dict(
    [
        ("auto", dict([("over-sampling", "not majority"), ("under-sampling", "not minority")])),
        ("all", dict([("over-sampling", "all"), ("under-sampling", "all")])),
        ("minority", dict([("over-sampling", "minority")])),
        ("majority", dict([("under-sampling", "majority")])),
        ("not minority", dict([("over-sampling", "not minority"), ("under-sampling", "not minority")])),
        ("not majority", dict([("over-sampling", "not majority"), ("under-sampling", "not majority")])),
    ]
)


def get_sampler_kwargs(context: GuaranteeCalculationContext) -> EnrichedKwargs:
    """
    Returns the arguments of a `fit_resample` call. Legacy `fit_sample` calls take the same arguments, so they are
    interpreted with the signature of `fit_resample`.

    NOTE: imbalanced-learn renamed `fit_sample` to `fit_resample` in 0.4, kept `fit_sample` as an alias for a while,
    and no longer provides it (e.g., in 0.14). Analyzed code that was written for older versions still calls it, so
    there is no reason to drop this support as long as such code is analyzed.
    """
    call_node = check_type(context.node, nodes.Call)
    endpoint = context.state.call_name_resolver.resolve(call_node)
    endpoint = check_type(endpoint, str)
    if not endpoint.endswith(_LEGACY_METHOD):
        kwargs = context.state.node_kwarg_resolver.get(call_node)
        return kwargs
    resample_endpoint = endpoint.removesuffix(_LEGACY_METHOD) + _RESAMPLE_METHOD
    resample_method = import_method(resample_endpoint)
    interface = get_function_interface(resample_method)
    plain_kwargs = build_kwargs_from_call(call_node, interface, set_defaults=True)
    kwargs = EnrichedKwargs.from_kwargs(plain_kwargs, context.state.data_tracer)
    return kwargs


def get_sampler_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """Returns the input that corresponds to the requested output: `X` for the first, and `y` for the second."""
    if context.output_idx is None or context.output_idx not in range(len(_SAMPLER_INPUT_PARAMETERS)):
        raise ValueError("The results of an imbalanced-learn sampler must be unpacked into X and y")
    kwargs = get_sampler_kwargs(context)
    data = kwargs.get_node(keyword=_SAMPLER_INPUT_PARAMETERS[context.output_idx], node_type=nodes.NodeNG)
    return data


def inherit_from_sampler_input(context: GuaranteeCalculationContext) -> Any:
    """Inherits the requested property from the input that corresponds to the requested output."""
    data = get_sampler_input(context)
    prop = context.state.property_resolver.get_property(
        node=data, property=context.property_name, column_name=context.target_column
    )
    return prop


def calculate_resampled_index_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of the outputs of a sampler that returns pandas outputs with a new
    default index (one entry per resampled row), and arrays for array inputs. In imbalanced-learn 0.14, every sampler
    but `RandomUnderSampler` does so, also when it only removes rows (e.g., `NearMiss`) or changes nothing
    (`FunctionSampler`). The index of an input that is not known to be either is unknown.
    """
    data = get_sampler_input(context)
    input_lineage = resolve_index_lineage(context, node=data)
    if isinstance(input_lineage, NoIndex) and context.property_name == INDEX_NAME:
        raise ValueError("An array has no index")
    if context.property_name == INDEX_NAME:
        # A default index has no name.
        return None
    lineage = _get_resampled_index_lineage(context, input_lineage=input_lineage)
    return lineage


def is_labels_output(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the requested output is the resampled `y`."""
    is_labels = context.output_idx == _LABELS_OUTPUT_IDX
    return is_labels


def get_resampled_class_counts(context: GuaranteeCalculationContext, *, sampling_type: SamplingType) -> dict[Any, int]:
    """
    Calculates the number of samples of every class after resampling, from the `value_counts` of `y` and the
    sampler's `sampling_strategy`. The counts are ordered by descending count, like `value_counts`.
    """
    kwargs = get_sampler_kwargs(context)
    labels = kwargs.get_node(keyword=_LABELS_PARAMETER, node_type=nodes.NodeNG)
    label_counts = context.state.property_resolver.get_property(node=labels, property="value_counts", with_any_column=True)
    class_counts = dict(label_counts)
    constructor_kwargs = get_constructor_kwargs(context)
    strategy = get_sampling_strategy(constructor_kwargs)
    resampled_counts = resample_class_counts(class_counts, strategy=strategy, sampling_type=sampling_type)
    # `sorted` is stable, so classes with equal counts keep their order.
    sorted_counts = sorted(resampled_counts.items(), key=lambda item: item[1], reverse=True)
    value_counts = dict(sorted_counts)
    return value_counts


def get_sampling_strategy(constructor_kwargs: EnrichedKwargs) -> Any:
    """Resolves a `sampling_strategy` that is a string, a number, or a dict with constant entries."""
    strategy = get_literal(constructor_kwargs, keyword="sampling_strategy")
    return strategy


def resample_class_counts(class_counts: dict[Any, int], *, strategy: Any, sampling_type: SamplingType) -> dict[Any, int]:
    """
    Calculates the class counts after over- or under-sampling with a `sampling_strategy`, as imbalanced-learn does.
    Over-sampling raises the targeted classes to the size of the majority class, and under-sampling lowers them to the
    size of the minority class. Invalid strategies raise a `ValueError`, like imbalanced-learn does.
    """
    target_stats = _sort_classes(class_counts)
    if isinstance(strategy, dict):
        resampled = _resample_with_dict(target_stats, strategy=strategy, sampling_type=sampling_type)
    elif isinstance(strategy, str):
        resampled = _resample_with_string(target_stats, strategy=strategy, sampling_type=sampling_type)
    elif isinstance(strategy, Real) and not isinstance(strategy, bool):
        resampled = _resample_with_ratio(target_stats, ratio=float(strategy), sampling_type=sampling_type)
    else:
        raise GuaranteeNotImplementedError(f"The sampling_strategy {strategy!r} is not supported")
    return resampled


def _get_resampled_index_lineage(context: GuaranteeCalculationContext, *, input_lineage: IndexLineage) -> IndexLineage:
    if isinstance(input_lineage, NoIndex):
        # An array input gives an array output.
        return input_lineage
    if not isinstance(input_lineage, TrackedIndex):
        # An input with an untracked index may also be an array.
        lineage = Unknown()
        return lineage
    lineage = get_fresh_range(context)
    return lineage


def _sort_classes(class_counts: dict[Any, int]) -> dict[Any, int]:
    """Orders the classes like `numpy.unique`, which determines how imbalanced-learn breaks ties."""
    try:
        labels = sorted(class_counts)
    except TypeError as ex:
        raise GuaranteeNotImplementedError("The class labels cannot be ordered like numpy.unique orders them") from ex
    target_stats = {label: class_counts[label] for label in labels}
    return target_stats


def _resample_with_string(target_stats: dict[Any, int], *, strategy: str, sampling_type: SamplingType) -> dict[Any, int]:
    """
    A string selects the targeted classes (e.g., every class but the majority), which over-sampling raises to the size
    of the majority class and under-sampling lowers to the size of the minority class. Other classes are unchanged.
    """
    if strategy not in _TARGETED_CLASSES:
        raise ValueError(f"Unknown sampling_strategy {strategy!r}")
    targets_per_type = _TARGETED_CLASSES[strategy]
    if sampling_type not in targets_per_type:
        raise ValueError(f"sampling_strategy={strategy!r} cannot be used for {sampling_type}")
    targeted = targets_per_type[sampling_type]
    # Like `max` and `min` in imbalanced-learn, these pick the first of tied classes.
    class_majority = max(target_stats, key=target_stats.get)
    class_minority = min(target_stats, key=target_stats.get)
    match targeted:
        case "all":
            targeted_classes = list(target_stats)
        case "minority":
            targeted_classes = [class_minority]
        case "majority":
            targeted_classes = [class_majority]
        case "not minority":
            targeted_classes = [label for label in target_stats if label != class_minority]
        case "not majority":
            targeted_classes = [label for label in target_stats if label != class_majority]
        case _:
            raise ValueError(f"Unknown targeted classes {targeted!r}")
    target_count = target_stats[class_majority] if sampling_type == "over-sampling" else target_stats[class_minority]
    resampled = dict(target_stats)
    for label in targeted_classes:
        resampled[label] = target_count
    return resampled


def _resample_with_dict(
    target_stats: dict[Any, int], *, strategy: dict[Any, int], sampling_type: SamplingType
) -> dict[Any, int]:
    """
    A dict sets the number of samples of the classes it lists, which must not shrink (over-sampling) or grow
    (under-sampling) a class. Other classes are unchanged.
    """
    resampled = dict(target_stats)
    for label, target in strategy.items():
        if label not in target_stats:
            raise ValueError(f"The sampling_strategy targets class {label!r}, which is not present in y")
        if target < 0:
            raise ValueError(f"The sampling_strategy requests a negative number of samples for class {label!r}")
        if sampling_type == "over-sampling" and target < target_stats[label]:
            raise ValueError(f"An over-sampler cannot reduce class {label!r} to {target} samples")
        if sampling_type == "under-sampling" and target > target_stats[label]:
            raise ValueError(f"An under-sampler cannot increase class {label!r} to {target} samples")
        resampled[label] = target
    return resampled


def _resample_with_ratio(target_stats: dict[Any, int], *, ratio: float, sampling_type: SamplingType) -> dict[Any, int]:
    """
    A ratio sets the size of the non-targeted class of a binary target relative to the other class: over-sampling raises
    the minority class to `ratio` times the majority class, and under-sampling lowers the majority class to the minority
    class divided by `ratio`.
    """
    if len(target_stats) != 2:
        raise ValueError("A float sampling_strategy is only supported for binary targets")
    class_majority = max(target_stats, key=target_stats.get)
    class_minority = min(target_stats, key=target_stats.get)
    resampled = dict(target_stats)
    if sampling_type == "over-sampling":
        for label, count in target_stats.items():
            if label == class_majority:
                continue
            # Same arithmetic as imbalanced-learn, including truncation towards zero.
            added = int(target_stats[class_majority] * ratio - count)
            if added <= 0:
                raise ValueError("The sampling_strategy would remove samples from the minority class")
            resampled[label] = count + added
        return resampled
    for label, count in target_stats.items():
        if label == class_minority:
            continue
        target = int(target_stats[class_minority] / ratio)
        if target > count:
            raise ValueError("The sampling_strategy would add samples to the majority class")
        resampled[label] = target
    return resampled
