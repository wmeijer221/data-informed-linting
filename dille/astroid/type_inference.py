# from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
import importlib
import inspect
import logging

import astroid

from dille.astroid.node_timestamp import get_timestamp_from
from dille.astroid.internal_to_public_alias_mapping import map_to_public_alias, find_related_aliases
from dille.tracing.data_tracer import DataTracer
from dille.util.exceptions.dille_exception import DilleException
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


logger = logging.getLogger(__name__)


class AstroidImportNameResolver:
    """
    This class does lightweight type inference to identify the name of a function
    that is being called. This can be imported, or a method called on some object.

    When dealing with incomplete data, it will fall back on the internal to public
    alias mapping, and fails when it cannot find a related name.
    """

    def __init__(self, data_tracer: DataTracer, use_cache: bool = True):
        assert data_tracer is not None, "data_tracer cannot be none"
        self._data_tracer = data_tracer
        self._imports: Mapping[str, Sequence[astroid.Import]] | None = None
        self.get_import_name_of_call = self._get_import_of_call_cached \
            if use_cache else self._get_import_name_of_call

    def get_import_name_of_call(self, call: astroid.Call):
        raise Exception("This method must be overwritten in `__init__`")

    @cache
    def _get_import_of_call_cached(self, call: astroid.Call):
        res = self._get_import_name_of_call(call)
        return res

    def _get_import_name_of_call(self, call: astroid.Call):
        assert isinstance(call.func, (astroid.Attribute, astroid.Name)), \
            "failed sanity check"
        func = call.func
        name = self._get_import_name_of_name(func)
        name = map_to_public_alias(name)
        return name

    def _get_import_name_of_name(self, named: astroid.Attribute | astroid.Name) -> str:
        assert isinstance(named, (astroid.Name, astroid.Attribute)), \
            "failed sanity check"
        module_parts = self._resolve_attribute_name(named)
        latest_import = self._get_latest_import(module_parts, named)
        latest_assigned_value = self._get_latest_assigned_value(
            module_parts, named)

        if latest_import is None and latest_assigned_value is None:
            raise DilleException(("Could not resolve name", named))
        elif latest_import is not None and (latest_assigned_value is None or get_timestamp_from(latest_import) > get_timestamp_from(latest_assigned_value)):
            # If import is the only thing, or if it happened after the last name assignment.
            module_name = ".".join(module_parts)
            return module_name
        else:
            # Either import_ is none at this point, meaning value must be not none, or
            # that the import happened before the name assignment.
            module_name = self._resolve_from_latest_assign_value(
                latest_assigned_value)
            suffix_parts = module_parts[1:]
            if len(suffix_parts) > 0:
                module_name = module_name + "." + ".".join(module_parts[1:])
            return module_name

    def _resolve_from_latest_assign_value(self, latest_assign_value: astroid.NodeNG):
        if isinstance(latest_assign_value, astroid.Call):
            name = self.get_import_name_of_call(latest_assign_value)
            name = self._identify_return_type(name)
            return name
        elif isinstance(latest_assign_value, (astroid.Name, astroid.Attribute)):
            name = self._get_import_name_of_name(latest_assign_value)
            return name
        elif isinstance(latest_assign_value, astroid.Subscript):
            name = self._identify_subscript_return_type(latest_assign_value)
            return name
        else:
            raise DilleNotImplementedError(
                "Resolve from latest assign value for type", latest_assign_value)

    def _resolve_attribute_name(self, attribute: astroid.Attribute) -> str:
        parts = list()
        current = attribute
        while isinstance(current, astroid.Attribute):
            parts.append(current.attrname)
            current = current.expr
        # NOTE: We can make this assumption because the code is preprocessed such that
        # the root of an attribute chain is always a name.
        assert isinstance(current, astroid.Name), "failed sanity check"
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
            assert isinstance(
                name, (astroid.Name, astroid.AssignName)), "failed sanity check"
            assert isinstance(
                name.parent, astroid.Assign), "failed sanity check"
            value = name.parent.value
        return value

    def _extract_imports_from_module(self, call: astroid.Call):
        if self._imports is not None:
            return
        current = call
        while not isinstance(current, astroid.Module):
            current = current.parent
        assert isinstance(current, astroid.Module), 'failed sanity check'
        imports = dict()
        for ele in current.body:
            # NOTE: we can limit this to imports as all scripts are preprocessed.
            if not isinstance(ele, astroid.Import):
                continue
            for name in ele.names:
                import_name = name[0]
                if import_name not in imports:
                    imports[import_name] = list()
                imports[import_name].append(ele)
        self._imports = imports

    def _identify_return_type(self, name: str) -> Sequence[str]:
        # Tries to load it using the final part as the loaded object (e.g., a function like pandas.read_csv)
        try:
            name = map_to_public_alias(name)
            import_parts = name.split(".")
            module_name = ".".join(import_parts[:-1])
            obj_name = import_parts[-1]
            module = importlib.import_module(module_name)
            obj = getattr(module, obj_name)
        except:
            obj = None

        # Tries to load it using the final two parts as the loaded objects (e.g., a function like pandas.DataFrame.dropna)
        if obj is None:
            try:
                # TODO: This piece of code works just fine, but is messier than it should be.
                # We remove the final bit as this will not be present in our public alias mapping.
                name = name.split(".")
                obj_name = name[-1]
                name = ".".join(name[:-1])
                name = map_to_public_alias(name)
                # We then add the final bit again so we have the full name.
                name = name + "." + obj_name
                # Then we resolve the name
                import_parts = name.split(".")
                module_name = ".".join(import_parts[:-2])
                obj_name = import_parts[-2]
                obj_name2 = import_parts[-1]
                module = importlib.import_module(module_name)
                obj = getattr(module, obj_name)
                obj = getattr(obj, obj_name2)
            except:
                obj = None

        if obj is None:
            raise Exception("Could not resolve method return type", name)
        is_class = inspect.isclass(obj)
        if is_class:
            return_types = [name]
        else:
            signature = inspect.signature(obj)
            if signature.return_annotation is inspect.Signature.empty:
                raise DilleException("Could not infer return type", name)
            annotations = [ele.strip()
                        for ele in signature.return_annotation.split("|")]
            return_types = set()
            for annotation in annotations:
                # NOTE: Using `find_related_aliases` makes it impossible to resolve return types for anything library
                # that we don't support in Dille, however, we only use name inference to identify guarantees and rules
                # anyways, so we don't need anything more detailed/precise.
                related_aliases = find_related_aliases(annotation)
                return_types.update(related_aliases)
            return_types = list(return_types)

        if len(return_types) == 0:
            raise DilleException("Could not find return type", name)
        if len(return_types) > 1:
            # TODO: I haven't run into this case yet, but we should probably implement it.
            raise DilleNotImplementedError(
                "Support for multiple inferred return types", name)

        return_type = return_types[0]
        return return_type

    def _identify_subscript_return_type(self, subscript: astroid.Subscript):
        # NOTE: We can assume a subscript is always directly applied to an attribute or a named object,
        # as we preprocess the code.
        assert isinstance(subscript.value, (astroid.Name,
                          astroid.Attribute)), "failed sanity check"
        subscript_value_name = self._get_import_name_of_name(subscript.value)
        subscript_name = subscript_value_name + "." + "__getitem__"
        try:
            return_type = self._identify_return_type(subscript_name)
        except DilleException as ex:
            logger.warning(
                ("Failed inferring return type of subscript, returning value type instead", ex))
            # TODO: We return the name of the object that we subscript on here, thus assuming that
            # the `__getitem__` method returns the same type of object as itself. This is obviously
            # wrong in the general case, but sort of works in our case as we implicitly assume dataframes
            # and series are the same thing, and subscripts on dataframes/series return dataframes/series.
            return subscript_value_name
        return return_type
