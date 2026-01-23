from collections.abc import Mapping, Sequence
from functools import cache
import inspect
import logging

import astroid

from dille.astroid.node_timestamp import get_timestamp_from
from dille.astroid.internal_to_public_alias_mapping import (
    map_to_public_alias,
    find_related_aliases,
    try_map_to_public_alias,
    is_public_alias,
)
from dille.tracing.data_tracer import DataTracer
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.util.dynamic_imports import import_object


logger = logging.getLogger(__name__)

# TODO: In some cases, when we fail to resolve a (sub-)name, we return the name
# that we tried to resolve itself (e.g., when we can't resolve subscript return types,
# or when the dynamic import fails), and in other cases we don't (e.g., when the return
# signature is empty). We should probably have a uniform means of dealing with these
# cases. Probably to just return the name itself in all cases. It's less accurate,
# but at least we've got something to work with then.


class CallNameResolver:
    """
    This class does lightweight type inference to identify the name of a function
    that is being called. This can be imported, or a method called on some object.

    When dealing with incomplete data, it will fall back on the internal to public
    alias mapping, and fails when it cannot find a related name.
    """

    def __init__(self, data_tracer: DataTracer, use_cache: bool = True):
        if data_tracer is None:
            raise DilleException("data_tracer cannot be none")
        self._data_tracer = data_tracer
        self._imports: Mapping[str, Sequence[astroid.nodes.Import]] | None = None
        self.resolve = self._resolve_cached if use_cache else self._resolve

    def resolve(self, call: astroid.nodes.Call) -> str:
        raise Exception("This method must be overwritten in `__init__`")

    @cache
    def _resolve_cached(self, call: astroid.nodes.Call) -> str:
        res = self._resolve(call)
        return res

    def _resolve(self, call: astroid.nodes.Call) -> str:
        if not isinstance(call.func, (astroid.nodes.Attribute, astroid.nodes.Name)):
            raise DilleException(f"Failed sanity check. Call function must be Attribute or Name, got {type(call.func)}")
        func = call.func
        name = self._get_import_name_of_name(func)
        name = map_to_public_alias(name)
        return name

    def _get_import_name_of_name(self, named: astroid.nodes.Attribute | astroid.nodes.Name) -> str:
        if not isinstance(named, (astroid.nodes.Name, astroid.nodes.Attribute)):
            raise DilleException(f"Failed sanity check. Named node must be Attribute or Name, got {type(named)}")
        module_parts = self._resolve_attribute_name(named)
        latest_import = self._get_latest_import(module_parts, named)
        latest_assigned_value = self._get_latest_assigned_value(module_parts, named)

        if latest_import is None and latest_assigned_value is None:
            name = ".".join(module_parts)
            return name
        elif latest_import is not None and (
            latest_assigned_value is None
            or get_timestamp_from(latest_import) > get_timestamp_from(latest_assigned_value)
        ):
            # If import is the only thing, or if it happened after the last name assignment.
            module_name = ".".join(module_parts)
            return module_name
        else:
            # Either the latest_import is none at this point, meaning value must be not
            # none, or the import happened before the name assignment.
            module_name = self._resolve_from_latest_assign_value(latest_assigned_value)
            module_name = ".".join((module_name, *module_parts[1:]))
            return module_name

    def _resolve_from_latest_assign_value(self, latest_assign_value: astroid.nodes.NodeNG):
        if isinstance(latest_assign_value, astroid.nodes.Call):
            name = self.resolve(latest_assign_value)
            name = self._identify_return_type(name)
            return name
        elif isinstance(latest_assign_value, (astroid.nodes.Name, astroid.nodes.Attribute)):
            name = self._get_import_name_of_name(latest_assign_value)
            return name
        elif isinstance(latest_assign_value, astroid.nodes.Subscript):
            name = self._identify_subscript_return_type(latest_assign_value)
            return name
        else:
            raise DilleNotImplementedError("Resolve from latest assign value for type", latest_assign_value)

    def _resolve_attribute_name(self, attribute: astroid.nodes.Attribute) -> str:
        parts = list()
        current = attribute
        while isinstance(current, astroid.nodes.Attribute):
            parts.append(current.attrname)
            current = current.expr
        # NOTE: We can make this assumption because the code is preprocessed such that
        # the root of an attribute chain is always a name.
        if not isinstance(current, astroid.nodes.Name):
            raise DilleException(f"Failed sanity check. Root of attribute chain must be Name, got {type(current)}")
        parts.append(current.name)
        parts.reverse()
        return parts

    def _get_latest_import(self, module_parts, call):
        self._extract_imports_from_module(call)
        module_name = ".".join(module_parts[:-1])
        import_ = None
        if module_name in self._imports:
            for imp_ in self._imports[module_name]:
                if get_timestamp_from(imp_) >= get_timestamp_from(call):
                    break
                import_ = imp_
        return import_

    def _get_latest_assigned_value(self, module_parts, call):
        # Finds the most recent related name assignment.
        value = None
        name_str = module_parts[0]
        trace = self._data_tracer.get_trace_from_key(name_str)
        if trace is not None:
            properties = trace.get_properties_at(call)
            name = properties.get_node()
            if not isinstance(name, (astroid.nodes.Name, astroid.nodes.AssignName)):
                raise DilleException(f"Failed sanity check. Trace node must be Name or AssignName, got {type(name)}")
            if not isinstance(name.parent, astroid.nodes.Assign):
                raise DilleException(f"Failed sanity check. Trace node parent must be Assign, got {type(name.parent)}")
            value = name.parent.value
        return value

    def _extract_imports_from_module(self, call: astroid.nodes.Call):
        if self._imports is not None:
            return
        current = call
        while not isinstance(current, astroid.nodes.Module):
            current = current.parent
        if not isinstance(current, astroid.nodes.Module):
            raise DilleException(f"Failed sanity check. Could not find Module parent, stopped at {type(current)}")
        imports = dict()
        for ele in current.body:
            # NOTE: we can limit this to imports as all scripts are preprocessed.
            if not isinstance(ele, astroid.nodes.Import):
                continue
            for name in ele.names:
                import_name = name[0]
                if import_name not in imports:
                    imports[import_name] = list()
                imports[import_name].append(ele)
        self._imports = imports

    def _identify_return_type(self, name: str) -> str:
        # Tries to replace the provided name with its respective public
        # alias by iterating over the different prefixes.
        name_parts = name.split(".")
        for i in range(len(name_parts), 0, -1):
            sub_module = ".".join(name_parts[:i])
            success, alias = try_map_to_public_alias(sub_module)
            if success or is_public_alias(sub_module):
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
        try:
            signature = inspect.signature(obj)
        except ValueError:
            # When it cannot find a signature (e.g., builtins), it'll raise a ValueError.
            return name
        if signature.return_annotation is inspect.Signature.empty:
            return name

        # Parses the return type annotation names to their full type names.
        annotations = signature.return_annotation.split("|")
        annotations = [ele.strip() for ele in annotations]
        return_types = set()
        for annotation in annotations:
            if name.startswith("pandas") and annotation == "Self":
                # TODO: Pandas uses `Self` to indicate that the return type
                # is exactly the same as the object on which a method is called.
                # We should have a more robust method for this, but we currently just
                # support this as an edge case.
                annotation = name.split(".")[-2]
            # NOTE: Using `find_related_aliases` makes it impossible to resolve return types for anything library
            # that we don't support in Dille, however, we only use name inference to identify guarantees and rules
            # anyways, so we don't need anything more detailed/precise.
            related_aliases = find_related_aliases(annotation)
            return_types.update(related_aliases)
        return_types = list(return_types)

        if len(return_types) == 0:
            return name
        elif len(return_types) > 1:
            # TODO: I haven't run into this case yet, but we should probably implement it.
            # This does trigger when we do not restrict the `internal_to_public_alias_mapping.json`
            # to only include types we support in Dille.
            raise DilleNotImplementedError("Support for multiple inferred return types", name)

        return_type = return_types[0]
        return return_type

    def _identify_subscript_return_type(self, subscript: astroid.nodes.Subscript):
        # NOTE: We can assume a subscript is always directly applied to an attribute or a named object,
        # as we preprocess the code.
        if not isinstance(subscript.value, (astroid.nodes.Name, astroid.nodes.Attribute)):
            raise DilleException(
                f"Failed sanity check. Subscript value must be Name or Attribute, got {type(subscript.value)}"
            )
        subscript_value_name = self._get_import_name_of_name(subscript.value)
        subscript_name = subscript_value_name + "." + "__getitem__"
        try:
            return_type = self._identify_return_type(subscript_name)
        except DilleException as ex:
            logger.warning(("Failed inferring return type of subscript, returning value type instead", ex))
            # TODO: We return the name of the object that we subscript on here, thus assuming that
            # the `__getitem__` method returns the same type of object as itself. This is obviously
            # wrong in the general case, but sort of works in our case as we implicitly assume dataframes
            # and series are the same thing, and subscripts on dataframes/series return dataframes/series.
            return subscript_value_name
        if return_type.endswith("__getitem__"):
            # This happens when we can't get type hints for the return type of a subscript,
            # however, the type `__get_item__` is also ALWAYS incorrect, so we just strip it
            # and assume the subscript return the type of the thing that was called.
            return_type = ".".join(return_type.split(".")[:-1])
        return return_type
