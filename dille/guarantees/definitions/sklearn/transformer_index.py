"""
Logic that the guarantees of the index properties (`index_lineage` and `index_name`, see
`dille.guarantees.calculators.index_lineage`) of scikit-learn transformers share. A transformer returns an array (or a
sparse matrix) without an index, unless `set_output(transform="pandas")` makes it return a DataFrame.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_NAME, NoIndex, Unknown, resolve_index_lineage
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property, inherit_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.util.check_type import check_type

_DEFAULT_OUTPUT_CONTAINER = "default"
_PANDAS_OUTPUT_CONTAINER = "pandas"
_SET_OUTPUT_METHOD = ".set_output"
_GLOBAL_CONFIGURATION_FUNCTIONS = ("set_config", "config_context")


def calculate_transformer_index_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of the result of a transformer's `transform` or `fit_transform`. It
    returns an array without an index by default. With `set_output(transform="pandas")`, it returns a DataFrame with the
    index of a DataFrame input `X`, or with a new default index for an array input. Other containers, and a global
    configuration that is not overridden, are not resolved.
    """
    container = _get_output_container(context)
    if container == _DEFAULT_OUTPUT_CONTAINER and context.property_name == INDEX_LINEAGE:
        lineage = NoIndex()
        return lineage
    if container == _DEFAULT_OUTPUT_CONTAINER and context.property_name == INDEX_NAME:
        raise ValueError("An array has no index")
    if container is None and context.property_name == INDEX_LINEAGE:
        # The container of a global configuration is not resolved, so neither is its index.
        lineage = Unknown()
        return lineage
    if container != _PANDAS_OUTPUT_CONTAINER:
        raise GuaranteeNotImplementedError(f"The index of the {container or 'globally configured'} output is not resolved")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    input_lineage = resolve_index_lineage(context, node=data)
    if isinstance(input_lineage, NoIndex):
        index_property = fresh_index_property(context)
        return index_property
    index_property = inherit_index_property(context, data=data)
    return index_property


def _get_output_container(context: GuaranteeCalculationContext) -> str | None:
    """
    Resolves the container that a transformer returns, as the last `set_output(transform=...)` on the estimator before
    the call configures it: `"default"` (NumPy arrays or sparse matrices) or another container, such as `"pandas"`.
    Returns `None` when the output is not set on the estimator while a global configuration (`sklearn.set_config` or
    `sklearn.config_context`) precedes the call. A `transform` that is not a constant raises.
    """
    call_node = check_type(context.node, nodes.Call)
    call_time = get_timestamp_from(call_node)
    container = _DEFAULT_OUTPUT_CONTAINER
    is_configured = False
    for traced_call in context.state.call_tracer.get_trace(call_node):
        if not isinstance(traced_call, nodes.Call) or get_timestamp_from(traced_call) >= call_time:
            continue
        endpoint = context.state.call_name_resolver.resolve(traced_call)
        if not isinstance(endpoint, str) or not endpoint.endswith(_SET_OUTPUT_METHOD):
            continue
        kwargs = context.state.node_kwarg_resolver.get(traced_call)
        transform = kwargs.get_const(keyword="transform")
        if transform is None:
            # `transform=None` leaves the configuration unchanged.
            continue
        container = transform
        is_configured = True
    if not is_configured and _precedes_global_output_configuration(context, call_time=call_time):
        # The global configuration is not resolved.
        return None
    return container


def _precedes_global_output_configuration(context: GuaranteeCalculationContext, *, call_time: int) -> bool:
    """Tests whether a call that may configure the output globally precedes the call, recognized by its name only."""
    module = context.node.root()
    for call in module.nodes_of_class(nodes.Call):
        func = call.func
        name = func.attrname if isinstance(func, nodes.Attribute) else getattr(func, "name", None)
        if name in _GLOBAL_CONFIGURATION_FUNCTIONS and get_timestamp_from(call) < call_time:
            return True
    # No global configuration precedes the call.
    return False
