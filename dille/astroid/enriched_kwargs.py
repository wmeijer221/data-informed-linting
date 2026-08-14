import logging
from typing import Any

import astroid.nodes as nodes

from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.function_interface import get_function_interface
from dille.astroid.kwargs import Kwarg, Kwargs, _is_astroid_kwarg_entry, build_kwargs_from_call
from dille.astroid.types import AstroidName
from dille.exceptions import DilleNotImplementedError
from dille.tracing.data_tracer import DataTracer
from dille.util.importing.dynamic_imports import import_object

logger = logging.getLogger(__name__)


class EnrichedKwargs(Kwargs):
    """
    Wrapper class for `Kwargs` that enriches its functionality by using
    Dille data tracing to resolve constants and names.
    """

    def __init__(self, kwargs: dict[str, Kwarg], data_tracer: DataTracer):
        super().__init__(kwargs)
        self._data_tracer = data_tracer

    @classmethod
    def from_kwargs(cls, kwargs: Kwargs, data_tracer: DataTracer) -> "EnrichedKwargs":
        inst = cls(kwargs._kwargs, data_tracer)
        return inst

    def get(self, keyword: str) -> Any:
        argument = super().get(keyword)
        if isinstance(argument, AstroidName):
            argument = self._data_tracer.resolve_to_canonical_name_node(argument)
        return argument

    def get_const(self, keyword: str) -> Any:
        argument = self._get_value(keyword)
        if isinstance(argument, nodes.Const):
            return argument.value
        elif isinstance(argument, AstroidName):
            argument = self._get_const_through_name_resolve(argument)
            return argument
        elif _is_astroid_kwarg_entry(argument):
            raise DilleNotImplementedError("No support for resolving astroid objects other than Name; recieved:", argument)
        else:
            return argument

    def _get_const_through_name_resolve(self, node: AstroidName) -> str:
        resolved_name = self._data_tracer.resolve_to_assigned_value_node(node)
        if not isinstance(resolved_name, nodes.Const):
            raise DilleNotImplementedError("Extracting constant from type", resolved_name)
        const = resolved_name.value
        return const


def build_enriched_kwargs_from_call(node: nodes.Call, data_tracer: DataTracer, set_defaults: bool = True) -> EnrichedKwargs:
    """Factory method to load `EnrichedKwargs` intead of `Kwargs` objects."""
    # TODO: We can't utilize caching here right now, so it's disabled, but it would be better if we did.
    resolver = CallNameResolver(data_tracer, use_cache=False)
    func_id = resolver.resolve(node)
    func = import_object(func_id)
    func_interface = get_function_interface(func)
    kwargs = build_kwargs_from_call(node, func_interface, set_defaults)
    kwargs = EnrichedKwargs(kwargs=kwargs._kwargs, data_tracer=data_tracer)
    return kwargs
