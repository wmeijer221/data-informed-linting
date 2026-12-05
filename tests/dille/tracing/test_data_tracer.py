import astroid
from astroid import nodes

from dille.tracing.data_tracer import DataTrace, DataTracer, format_as_subscript


class TestDataTracer:
    def setup_method(self):
        self._data_tracer = DataTracer()

    def test_format_as_subscript(self):
        key = format_as_subscript("asdf")
        assert isinstance(key, str), type(key)

    def test_add_assignname(self):
        code = "a = foo(3)"
        ast = astroid.parse(code, apply_transforms=False)
        assign = ast.body[0]
        assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
        target = assign.targets[0]
        key = self._data_tracer.add_trace(target)

        assert not isinstance(key, list), type(key)
        assert len(key) == 1, len(key)
        assert key[0] == "a", key[0]

        trace = self._data_tracer.get_trace_with_key(key)
        assert isinstance(trace, DataTrace), type(trace)
        assert trace.get_node() == target, trace.get_node()

    def test_add_const_subscript(self):
        code = "a = foo(1)\na['b'] = foo(3)"
        ast = astroid.parse(code, apply_transforms=False)

        name_assign = ast.body[0]
        assert isinstance(name_assign, nodes.Assign), f"test code error: expected Assign, not {type(name_assign)}"
        target = name_assign.targets[0]
        assert isinstance(target, nodes.AssignName), f"test code error: expected AssignName, not {type(target)}"
        _ = self._data_tracer.add_trace(target)

        sub_assign = ast.body[1]
        assert isinstance(sub_assign, nodes.Assign), f"test code error: expected Assign, not {type(sub_assign)}"
        target = sub_assign.targets[0]
        assert isinstance(target, nodes.Subscript), f"test code error: expected Subscript, not {type(target)}"
        key = self._data_tracer.add_trace(target)

        assert isinstance(key, list), type(key)
        assert len(key) == 1, len(key)

        i = 0
        assert len(key[i]) == 2, len(key[i])
        assert key[i][0] == "a", key[i][0]
        sub_key = format_as_subscript("b")
        assert key[i][1] == sub_key, key[i][1]

        trace = self._data_tracer.get_trace_with_key(key[0])
        assert isinstance(trace, DataTrace), type(trace)
        assert trace.get_node() == target, trace.get_node()

    def test_add_list_subscript(self):
        code = "q = foo(1)\nq[['b', 'c', 'd', 'e']] = foo(3)"
        ast = astroid.parse(code, apply_transforms=False)

        name_assign = ast.body[0]
        assert isinstance(name_assign, nodes.Assign), f"test code error: expected Assign, not {type(name_assign)}"
        target = name_assign.targets[0]
        assert isinstance(target, nodes.AssignName), f"test code error: expected AssignName, not {type(target)}"
        _ = self._data_tracer.add_trace(target)

        sub_assign = ast.body[1]
        assert isinstance(sub_assign, nodes.Assign), f"test code error: expected Assign, not {type(sub_assign)}"
        target = sub_assign.targets[0]
        assert isinstance(target, nodes.Subscript), f"test code error: expected Subscript, not {type(target)}"
        keys = self._data_tracer.add_trace(target)

        assert isinstance(keys, list), type(keys)
        assert len(keys) == 4, len(keys)

        const_list = ["b", "c", "d", "e"]
        for i, key in enumerate(keys):
            assert len(key) == 2, len(key)
            assert key[0] == "q", key[0]
            sub_key = format_as_subscript(const_list[i])
            assert key[1] == sub_key, key[1]

            trace = self._data_tracer.get_trace_with_key(key)
            assert isinstance(trace, DataTrace), type(trace)
            assert trace.get_node() == target, trace.get_node()

    def test_add_name_subscript(self):
        code = "r = foo(1)\nfeat = ['b1', 'c2', 'd3', 'e4']\nr[feat] = foo(3)"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            assert isinstance(
                target, nodes.AssignName | nodes.Subscript
            ), f"test code error: expected AssignName | Subscript, not {type(target)}"
            keys = self._data_tracer.add_trace(target)

        assert isinstance(keys, list), type(keys)
        assert len(keys) == 4, len(keys)

        const_list = ["b1", "c2", "d3", "e4"]
        for i, key in enumerate(keys):
            assert len(key) == 2, len(key)
            assert key[0] == "r", key[0]
            sub_key = format_as_subscript(const_list[i])
            assert key[1] == sub_key, key[1]

            trace = self._data_tracer.get_trace_with_key(key)
            assert isinstance(trace, DataTrace), type(trace)
            assert trace.get_node() == target, trace.get_node()

    def test_add_tuple_names(self):
        code = "a, b, c, d = foo(6)"
        ast = astroid.parse(code, apply_transforms=False)

        assign = ast.body[0]
        assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
        target = assign.targets[0]
        assert isinstance(target, nodes.Tuple), f"test code error: expected Tuple, not {type(target)}"
        keys = self._data_tracer.add_trace(target)

        targets = [ele for ele in target.elts]

        assert isinstance(keys, list), type(keys)
        assert len(keys) == 4, len(keys)

        key_names = ["a", "b", "c", "d"]
        for i, key in enumerate(keys):
            assert len(key) == 1, len(key)
            assert key[0] == key_names[i]

            trace = self._data_tracer.get_trace_with_key(key)
            assert trace.get_node() == targets[i], trace.get_node()

    def test_add_list_names(self):
        code = "[k, d, f, h] = foo(6)"
        ast = astroid.parse(code, apply_transforms=False)

        assign = ast.body[0]
        assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
        target = assign.targets[0]
        assert isinstance(target, nodes.List), f"test code error: expected List, not {type(target)}"
        keys = self._data_tracer.add_trace(target)

        targets = [ele for ele in target.elts]

        assert isinstance(keys, list), type(keys)
        assert len(keys) == 4, len(keys)

        key_names = ["k", "d", "f", "h"]
        for i, key in enumerate(keys):
            assert len(key) == 1, len(key)
            assert key[0] == key_names[i]

            trace = self._data_tracer.get_trace_with_key(key)
            assert trace.get_node() == targets[i], trace.get_node()

    def test_resolve_name_to_canon_name(self):
        code = "a = foo(asdf)\nb = a\nc=b"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            assert isinstance(
                target, nodes.AssignName | nodes.Subscript
            ), f"test code error: expected AssignName | Subscript, not {type(target)}"
            _ = self._data_tracer.add_trace(target)

        # assert isinstance(keys, DataTrace), f"test code error: expected DataTrace, not {type(keys)}"

        start_name = ast.body[2]
        assert isinstance(start_name, nodes.Assign), f"test code error: expected Assign, not {type(start_name)}"
        start_name = start_name.targets[0]
        assert isinstance(start_name, nodes.AssignName), f"test code error: expected AssignName, not {type(start_name)}"

        canon_name = ast.body[0]
        assert isinstance(canon_name, nodes.Assign), f"test code error: expected Assign, not {type(canon_name)}"
        canon_name = canon_name.targets[0]

        resolved_name = self._data_tracer.resolve_to_canonical_name_node(start_name)

        assert canon_name == resolved_name, resolved_name

    def test_resolve_parameter_to_canon_name(self):
        code = "a = foo(asdf)\nb = a\nc=b\nd = bar(c)"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            _ = self._data_tracer.add_trace(target)

        start_name = ast.body[3]
        assert isinstance(start_name, nodes.Assign), f"test code error: expected Assign, not {type(start_name)}"
        start_name = start_name.value
        assert isinstance(start_name, nodes.Call), f"test code error: expected Call, not {type(start_name)}"
        start_name = start_name.args[0]
        assert isinstance(start_name, nodes.Name), f"test code error: expected Name, not {type(start_name)}"

        canon_name = ast.body[0]
        assert isinstance(canon_name, nodes.Assign), f"test code error: expected Assign, not {type(canon_name)}"
        canon_name = canon_name.targets[0]

        resolved_name = self._data_tracer.resolve_to_canonical_name_node(start_name)

        assert canon_name == resolved_name, resolved_name

    def test_resolve_name_to_value(self):
        code = "a = foo(asdf)\nb = a\nc=b"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            assert isinstance(
                target, nodes.AssignName | nodes.Subscript
            ), f"test code error: expected AssignName | Subscript, not {type(target)}"
            _ = self._data_tracer.add_trace(target)

        # assert isinstance(keys, DataTrace), f"test code error: expected DataTrace, not {type(keys)}"

        start_name = ast.body[2]
        assert isinstance(start_name, nodes.Assign), f"test code error: expected Assign, not {type(start_name)}"
        start_name = start_name.targets[0]
        assert isinstance(start_name, nodes.AssignName), f"test code error: expected AssignName, not {type(start_name)}"

        value_node = ast.body[0]
        assert isinstance(value_node, nodes.Assign), f"test code error: expected Assign, not {type(value_node)}"
        value_node = value_node.value

        resolved_value_node = self._data_tracer.resolve_to_assigned_value_node(start_name)

        assert value_node == resolved_value_node, resolved_value_node

    def test_resolve_parameter_to_value(self):
        code = "a = foo(asdf)\nb = a\nc=b\nd = bar(c)"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            _ = self._data_tracer.add_trace(target)

        start_name = ast.body[3]
        assert isinstance(start_name, nodes.Assign), f"test code error: expected Assign, not {type(start_name)}"
        start_name = start_name.value
        assert isinstance(start_name, nodes.Call), f"test code error: expected Call, not {type(start_name)}"
        start_name = start_name.args[0]
        assert isinstance(start_name, nodes.Name), f"test code error: expected Name, not {type(start_name)}"

        value_node = ast.body[0]
        assert isinstance(value_node, nodes.Assign), f"test code error: expected Assign, not {type(value_node)}"
        value_node = value_node.value

        resolved_value_node = self._data_tracer.resolve_to_assigned_value_node(start_name)

        assert value_node == resolved_value_node, resolved_value_node

    def test_resolves_name_to_directly_assigned_name_without_following_names(self) -> None:
        code = "a = foo(asdf)\nb = a\nc = b"
        ast = astroid.parse(code, apply_transforms=False)

        for assign in ast.body:
            assert isinstance(assign, nodes.Assign), f"test code error: expected Assign, not {type(assign)}"
            target = assign.targets[0]
            _ = self._data_tracer.add_trace(target)

        start_name = ast.body[2]
        assert isinstance(start_name, nodes.Assign), f"test code error: expected Assign, not {type(start_name)}"
        value_node = start_name.value
        assert isinstance(value_node, nodes.Name), f"test code error: expected Name, not {type(value_node)}"
        start_name = start_name.targets[0]
        assert isinstance(start_name, nodes.AssignName), f"test code error: expected AssignName, not {type(start_name)}"

        resolved_value_node = self._data_tracer.resolve_to_assigned_value_node(start_name, follow_names=False)

        assert value_node == resolved_value_node, resolved_value_node
