import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any, Iterable

import astroid.nodes as nodes

from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.exceptions.safe import safe
from dille.tracing.column_attributes import is_column_attribute
from dille.util.check_type import check_type
from dille.util.importing.aliases.aliases import Aliases
from dille.util.importing.dynamic_imports import import_object

logger = logging.getLogger(__name__)

# The names of the type of a frame, whose attributes can be its columns (e.g., `df.a`).
# TODO: A column (e.g., `df["a"]`) has this type too, as `DataFrame.__getitem__` isn't annotated (#102).
_DATAFRAME_TYPES = ("pandas.DataFrame", "pandas.core.frame.DataFrame")


class NameResolverError(DilleAstroidNodeException):
    """Exception thats thrown when the name resolution process throws an exception."""


# TODO: When resolving a (sub-)name fails, we sometimes return the name itself and sometimes don't; this should be
# uniform (#102).


class CallNameResolver:
    """
    This class does lightweight type inference to identify the name of a function
    that is being called. This can be imported, or a method called on some object.

    When dealing with incomplete data, it will fall back on the internal to public
    alias mapping, and fails when it cannot find a related name.
    """

    def __init__(self, state: CheckerState):
        self._state = state
        self._imports: Mapping[str, Sequence[nodes.Import]] | None = None
        # We extract the supported packages from our rule set, and
        # find the relevant aliases.
        self._aliases = Aliases(list(), list())

    def set_aliases(self, alias_endpoint_sources: Iterable[str]):
        if alias_endpoint_sources is None:
            return Aliases(list(), list())
        modules = {definition.split(".")[0] for definition in alias_endpoint_sources}
        aliases = Aliases(list(modules), list(alias_endpoint_sources))
        self._aliases = aliases

    @safe
    @raise_as(NameResolverError)
    def resolve(self, call: nodes.Call) -> str:
        if not isinstance(call.func, nodes.Attribute | nodes.Name):
            raise NotImplementedError(
                f"Unsupported call.func type {type(call.func)}; supported are astroid.nodes.Attribute, astroid.nodes.Name"
            )
        func = call.func
        name = self._get_import_name_of_name(func)
        name = self._aliases.map_to_public_alias(name)
        return name

    def _get_import_name_of_name(self, called_node: nodes.Attribute | nodes.Name) -> str:
        module_parts = self._resolve_attribute_name(called_node)
        latest_import = self._get_latest_import(module_parts, called_node)
        latest_assigned_value = self._get_latest_assigned_value(module_parts, called_node)

        if latest_import is None and latest_assigned_value is None:
            name = ".".join(module_parts)
            return name
        elif latest_import is not None and (
            latest_assigned_value is None or get_timestamp_from(latest_import) > get_timestamp_from(latest_assigned_value)
        ):
            # If import is the only thing, or if it happened after the last name assignment.
            module_name = ".".join(module_parts)
            return module_name

        else:
            if latest_assigned_value is None:
                raise TypeError("latest_assigned_value cannot be None.")
            if not isinstance(latest_assigned_value, nodes.NodeNG):
                raise TypeError("Expected nodes.NodeNG, received", type(latest_assigned_value))
            root_type = self._resolve_from_latest_assign_value(latest_assigned_value)
            reads_column = self._reads_column(called_node, root_type=root_type)
            if reads_column:
                # A column that is read as an attribute (e.g., `df.a` in `df.a.astype`) has the type of its subscript
                # (`df["a"]`), as pandas reads it.
                column_type = self._identify_item_type(root_type)
                module_name = ".".join((column_type, *module_parts[2:]))
                return module_name
            module_name = ".".join((root_type, *module_parts[1:]))
            return module_name

    def _reads_column(self, node: nodes.Attribute | nodes.Name, *, root_type: str) -> bool:
        """
        Returns whether the attribute that `node` reads from its root name, whose object has the type `root_type`, is a
        column of that object (e.g., `df.a` in `df.a.astype`, or `df.a` itself).
        """
        if root_type not in _DATAFRAME_TYPES:
            # Only a frame has columns. Deciding it for the attributes of other objects (e.g., `grid.best_estimator_`) would
            # request the columns of objects that have none.
            return False
        root_attribute = node
        while isinstance(root_attribute, nodes.Attribute) and isinstance(root_attribute.expr, nodes.Attribute):
            root_attribute = root_attribute.expr
        if not isinstance(root_attribute, nodes.Attribute):
            # The node is the name itself.
            return False
        is_called = isinstance(root_attribute.parent, nodes.Call) and root_attribute.parent.func is root_attribute
        if is_called:
            # A called attribute is a method (e.g., `df.dropna` in `df.dropna()`), also when it isn't one of a frame (e.g., a
            # method of a Series, which a column is mistaken for, #102).
            return False
        is_column = is_column_attribute(root_attribute, self._state)
        return is_column

    def _resolve_from_latest_assign_value(self, latest_assign_value: nodes.NodeNG):
        if isinstance(latest_assign_value, nodes.Call):
            name = self.resolve(latest_assign_value)
            if name is None:
                raise TypeError("Resolved call name cannot be None.")
            if not isinstance(name, str):
                raise TypeError("Expected str, received", type(name))
            name = self._identify_return_type(name)
            return name
        elif isinstance(latest_assign_value, (nodes.Name, nodes.Attribute)):
            name = self._get_import_name_of_name(latest_assign_value)
            return name
        elif isinstance(latest_assign_value, nodes.Subscript):
            name = self._identify_subscript_return_type(latest_assign_value)
            return name
        else:
            raise NotImplementedError("Resolve from latest assign value for type", latest_assign_value)

    def _resolve_attribute_name(self, attribute: nodes.Attribute | nodes.Name) -> list[str]:
        parts = list()
        current = attribute
        while isinstance(current, nodes.Attribute):
            parts.append(current.attrname)
            current = current.expr
        # NOTE: We can make an assumption that current is a name because
        # the code is preprocessed such that the root of an attribute chain
        # is always a name.
        # TODO: Calls on an expression that the preprocessing leaves nested (e.g., `(a > b).astype(int)`) raise at this
        # type check (#92).
        current = check_type(current, nodes.Name)
        parts.append(current.name)
        parts.reverse()
        return parts

    def _get_latest_import(self, module_parts, call):
        self._extract_imports_from_module(call)
        module_name = ".".join(module_parts[:-1])
        import_ = None
        call_timestamp = get_timestamp_from(call)
        if self._imports is None:
            raise TypeError("self._imports cannot be None.")
        if module_name in self._imports:
            for imp_ in self._imports[module_name]:
                imp_timestamp = get_timestamp_from(imp_)
                if imp_timestamp >= call_timestamp:
                    break
                import_ = imp_
        return import_

    def _get_latest_assigned_value(self, module_parts: list[str], call: nodes.Call) -> nodes.NodeNG | None:
        # Finds the most recent related name assignment.
        value = None
        name_key = (module_parts[0],)
        trace_exists = self._state.data_tracer.trace_exists(name_key)
        if trace_exists:
            trace = self._state.data_tracer.get_trace_with_key(name_key)
            name = trace.get_properties_at(call)
            if name is None:
                raise TypeError("name cannot be None.")
            if not isinstance(name, nodes.Name | nodes.AssignName):
                raise TypeError(f"Expected nodes.Name | nodes.AssignName for name, received {type(name)}")
            if isinstance(name.parent, nodes.Tuple):
                # An element of a tuple alias (e.g., `a` in `a, b = x, y`) has the value of the object that it refers to.
                # TODO: The value of a name that a value is unpacked into (e.g., `a` in `a, b = pair`) is not resolved (#137).
                name = self._state.data_tracer.resolve_to_canonical_name_node(name)
            if name.parent is None:
                raise TypeError("name.parent cannot be None.")
            if not isinstance(name.parent, nodes.Assign):
                raise TypeError(f"Expected nodes.Assign for name.parent, received {type(name.parent)}")
            value = name.parent.value
        return value

    def _extract_imports_from_module(self, call: nodes.Call):
        if self._imports is not None:
            return
        current = call
        while not isinstance(current, nodes.Module):
            current = current.parent
        if not isinstance(current, nodes.Module):
            raise NotImplementedError(
                f"Unsupported current type {type(current)};" "supported root types are astroid.nodes.Module."
            )
        imports = dict()
        for ele in current.body:
            # NOTE: we can limit this to imports as all scripts are preprocessed.
            if not isinstance(ele, nodes.Import):
                continue
            for name in ele.names:
                import_name = name[0]
                if import_name not in imports:
                    imports[import_name] = list()
                imports[import_name].append(ele)
        self._imports = imports

    @cache
    def _identify_return_type(self, name: str) -> str:
        # Tries to replace the provided name with its respective public
        # alias by iterating over the different prefixes.
        name_parts = name.split(".")
        for i in range(len(name_parts), 0, -1):
            sub_module = ".".join(name_parts[:i])
            success, alias = self._aliases.try_map_to_public_alias(sub_module)
            if success or self._aliases.is_public_alias(sub_module):
                name = ".".join((alias, *name_parts[i:]))
                break

        # Imports said object.
        try:
            obj = import_object(name)
        except ImportError as ex:
            # NOTE: This will cause trouble when the root of the call we're resolving
            # executes said call on the return type of the current name; i.e.,
            # `x = module.function(); y = x.f()`, resolving to `module.function.f`,
            # which is incorrect when `module.function` returns ANYTHING else.
            logger.warning(("Could not resolve method return type", name, ex))
            return name

        # Figures out the return type based on that, depending
        # on whether it's a class/constructor or a regular method.
        if inspect.isclass(obj):
            # When it's a class/constructor, it's the name itself
            return name

        # When it's a regular method, it resolves the return type
        if not isinstance(obj, Callable):
            return name

        signature = get_signature(obj)
        if signature is None:
            return name
        if signature.return_annotation is inspect.Signature.empty:
            # TODO: scikit-learn doesn't annotate return types. Methods that return the estimator itself (e.g., `fit`,
            # `set_params`, and `set_output`) document `self : object` in their docstrings only, so calls on a name that is
            # assigned their result (e.g., `model.predict(X)` after `model = model.fit(X, y)`) resolve to an endpoint such
            # as `sklearn.ensemble.RandomForestClassifier.fit.predict`, which no rule or guarantee targets (#136).
            return name

        # Parses the return type annotation names to their full type names.
        annotations = signature.return_annotation.split("|")
        annotations = [ele.strip() for ele in annotations]
        return_types = set()
        for annotation in annotations:
            if name.startswith("pandas") and annotation == "Self":
                # TODO: Pandas uses `Self` to indicate that the return type is the object's own type, which we currently only
                # support as an edge case (#102).
                annotation = name.split(".")[-2]
            # NOTE: Using `find_related_aliases` makes it impossible to resolve return types for anything library
            # that we don't support in Dille, however, we only use name inference to identify guarantees and rules
            # anyways, so we don't need anything more detailed/precise.
            related_aliases = self._aliases.find_related_aliases(annotation)
            return_types.update(related_aliases)
        return_types = list(return_types)

        if len(return_types) == 0:
            return name
        elif len(return_types) > 1:
            # TODO: Support multiple inferred return types (#102).
            raise NotImplementedError("Support for multiple inferred return types", name)

        return_type = return_types[0]
        return return_type

    def _identify_subscript_return_type(self, subscript: nodes.Subscript):
        # NOTE: We can assume a subscript is always directly applied to an attribute or a named object,
        # as we preprocess the code.
        if not isinstance(subscript.value, (nodes.Name, nodes.Attribute)):
            raise NotImplementedError(
                f"Unsupported subscript.value type {type(subscript.value)};"
                "supported root types are astroid.nodes.Name, astroid.nodes.Attribute."
            )
        subscript_value_name = self._get_import_name_of_name(subscript.value)
        return_type = self._identify_item_type(subscript_value_name)
        return return_type

    def _identify_item_type(self, value_name: str) -> str:
        """Returns the type of a subscript (`__getitem__`) of an object of the type `value_name` (e.g., `df["a"]`)."""
        subscript_name = value_name + "." + "__getitem__"
        try:
            return_type = self._identify_return_type(subscript_name)
        except Exception as ex:
            logger.warning(("Failed inferring return type of subscript, returning value type instead", ex))
            # TODO: This assumes that `__getitem__` returns the same type as the subscripted object (#102).
            return value_name
        if return_type.endswith("__getitem__"):
            # This happens when we can't get type hints for the return type of a subscript,
            # however, the type `__get_item__` is also ALWAYS incorrect, so we just strip it
            # and assume the subscript return the type of the thing that was called.
            return_type = ".".join(return_type.split(".")[:-1])
        return return_type


@cache
def get_signature(obj: Any) -> inspect.Signature | None:
    try:
        sig = inspect.signature(obj)
    except ValueError as ex:
        # When it cannot find a signature (e.g., builtins), it'll raise a ValueError.
        logger.error(repr(ex))
        return None
    return sig
