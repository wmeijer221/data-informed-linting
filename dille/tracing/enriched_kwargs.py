import logging

import astroid

from dille.astroid.kwargs import Kwargs, KwargMapping
from dille.astroid.call_arguments import extract_call_arguments
from dille.astroid.type_inference import AstroidImportNameResolver
from dille.astroid.function_interface import get_function_interface
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.util.dynamic_imports import import_object
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


logger = logging.getLogger(__name__)

# TODO: Move this to dille.astroid
class EnrichedKwargs(Kwargs):
    """
    Wrapper class for `Kwargs` that enriches its functionality by using
    Dille data tracing to resolve e.g., constants.
    """

    def __init__(self, kwargs: Kwargs | KwargMapping, data_tracer: DataTracer):
        if isinstance(kwargs, Kwargs):
            super().__init__(kwargs._kwargs)
        else:
            super().__init__(kwargs)

        self._data_tracer = data_tracer
        self.__key: str | None = None

    def get_const(self, key: str):
        self.__key = key
        const, success = self._get_const_from_kwarg()
        if not success:
            const = self._get_const_through_name_resolve()
        return const

    def _get_const_from_kwarg(self):
        try:
            const = super().get_const(self.__key)
            return const, True
        except DilleNotImplementedError as ex:
            logger.debug(("Ignoring Kwarg exception", ex))
            return None, False

    def _get_const_through_name_resolve(self):
        node = super().get(self.__key)
        try:
            trace: DataTrace = self._data_tracer.get_trace(node)
        except Exception as ex:
            raise DilleNotImplementedError(
                "Resolving constant for type raised exception", node, ex)
        # Gets the related node of the latest assignment.
        properties = trace.get_properties_at(node)
        node = properties.get_node()
        # Filters supported.
        if not isinstance(node.parent, (astroid.Assign, astroid.AnnAssign)):
            raise DilleNotImplementedError(
                "Constants can only be extracted from assignments, not type", node.parent)
        if not isinstance(node.parent.value, astroid.Const):
            raise DilleNotImplementedError(
                "Extracting constant from type", node.parent.value)
        # Grabs the constant
        const = node.parent.value.value
        return const


def extract_call_arguments_from_call(
    node: astroid.Call, data_tracer: DataTracer, set_defaults: bool = True
) -> EnrichedKwargs:
    """Factory method to load `EnrichedKwargs` intead of `Kwargs` objects."""
    # TODO: We can't utilize caching here right now, so it's disabled, but it would be better if we did.
    resolver = AstroidImportNameResolver(data_tracer, use_cache=False)
    func_id = resolver.get_import_name_of_call(node)
    func = import_object(func_id)
    func_interface = get_function_interface(func)
    kwargs = extract_call_arguments(node, func_interface, set_defaults)
    kwargs = EnrichedKwargs(kwargs=kwargs, data_tracer=data_tracer)
    return kwargs
