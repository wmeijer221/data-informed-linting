from collections.abc import Sequence

import astroid

from dille.util.astroid_utils import get_function_id_from_func


class ObjectCallTracer:
    """Simple memento object that stores the trace of function calls on any particular object."""

    def __init__(self):
        self._call_trace = dict()

    def add_new_object(self, assign_node: astroid.Assign) -> bool:
        """Adds a new object to the trace."""

        # This somewhat verifies whether it's a constructor call. Not really, though.
        source_node = assign_node.value
        if not isinstance(source_node, astroid.Call):
            return False

        added_anything = False
        for target in assign_node.targets:

            # NOTE: I assume the target is one element of type AssignName.
            # TODO: This should allow astroid.Name as well and trace its calls separately.
            if not isinstance(target, astroid.AssignName):
                continue

            object_name = target.name

            self._call_trace[object_name] = list()
            added_call = self._add_call(object_name, source_node)

            if not added_call:
                del self._call_trace[object_name]
            else:
                added_anything = True

        return added_anything

    def add_new_call(self, call_node: astroid.Call) -> bool:
        """Adds a function call to the trace."""

        source_node = get_function_id_from_func(call_node.func)
        obj_name = source_node[0]

        if obj_name not in self._call_trace:
            return False

        added_call = self._add_call(obj_name, call_node)

        return added_call

    def _add_call(self, object_name, call_node: astroid.Call) -> bool:
        self._call_trace[object_name].append(call_node)
        return True

    def get_trace_from_call(self, call_node: astroid.Call) -> Sequence[astroid.Call] | None:
        """Retrieves the trace of function calls for a specific object."""
        func_id = get_function_id_from_func(call_node.func)
        obj_name = func_id[0]

        if obj_name not in self._call_trace:
            return None

        trace = self._call_trace[obj_name]

        return trace

    def get_last_related_call(self, call_node: astroid.Call, *, method_name: str) -> astroid.Call | None:
        trace = self.get_trace_from_call(call_node)
        last_call = [
            call for call in trace if call.full_name.endswith(method_name)]
        if len(last_call) > 0:
            return last_call[-1]
        return None
