import gc
import weakref
from textwrap import dedent

import astroid
import pytest
from astroid import nodes

from dille.base.checker_state import CheckerState
from dille.tracing.data_tracer import DataTrace, DataTraceException, DataTracer, format_as_subscript, parse_subscript
from dille.util.check_type import check_type
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES


class TestDataTracer:
    def setup_method(self):
        self._data_tracer = DataTracer(CheckerState())

    def test_format_as_subscript(self):
        key = format_as_subscript("asdf")
        assert isinstance(key, str), type(key)

    def test_parses_the_labels_that_are_formatted_as_subscripts(self) -> None:
        # Each case lists a label, and the label that is parsed from its formatted key part, which is a string.
        cases = [("a", "a"), (0, "0"), ("[a]", "[a]"), ("", "")]
        for label, expected_label in cases:
            parsed_label = parse_subscript(format_as_subscript(label))

            assert parsed_label == expected_label, label

    def test_parses_no_label_from_a_name(self) -> None:
        for key_part in ["df", "[df", "df]", ""]:
            parsed_label = parse_subscript(key_part)

            assert parsed_label is None, key_part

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
        code = dedent("""
            a = foo(asdf)
            b = a
            c = b
            """)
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


class TestCanonicalNamesOfTupleTargets:
    """
    The canonical name of an element of a tuple target. An element that a tuple of names is assigned to (e.g., `a` in
    `a, b = x, y`) is an alias of the name at its position, like a name that a name is assigned to. An element that one
    value is unpacked into (e.g., `a` in `a, b = pair`) is an object of its own, even when that value is a name.
    """

    def test_resolves_tuple_aliases_to_the_name_at_their_position(self) -> None:
        # Each case aliases `x` and `y`, and lists the aliased name that is used, and the name that it refers to.
        cases = [
            ("a, b = x, y", "a", "x"),
            ("a, b = x, y", "b", "y"),
            ("a, b = [x, y]", "b", "y"),
            ("a, b = x, y\nc = b", "c", "y"),
            ("a = y\nb, c = x, a", "c", "y"),
            ("x, y = y, x", "x", "y"),
        ]
        for aliasing, used_name, aliased_name in cases:
            code = dedent("""
                x = foo()
                y = bar()
                __ALIASING__
                result = use(__USED_NAME__)
                """)
            # Replacing the placeholders after `dedent` keeps multi-line aliasing from breaking its common indentation.
            code = code.replace("__ALIASING__", aliasing)
            code = code.replace("__USED_NAME__", used_name)
            # A tracer per case, as a tracer keeps the first node that it traces at a line.
            data_tracer = DataTracer(CheckerState())
            ast = _add_traces_of_targets(data_tracer, code)

            canonical_name = data_tracer.resolve_to_canonical_name_node(_get_used_name(ast))

            aliased_target = find_node(ast.body, string_match(f"{aliased_name} = ")).targets[0]
            assert canonical_name is aliased_target, (aliasing, canonical_name)

    def test_resolves_unpacked_names_to_themselves(self) -> None:
        # Each case unpacks a value into `a` and `b`, and lists the name that is used.
        cases = [
            ("a, b = pair", "a"),
            ("a, b = pair", "b"),
            ("a, b = foo()", "a"),
        ]
        for unpacking, used_name in cases:
            code = dedent(f"""
                pair = foo()
                {unpacking}
                result = use({used_name})
                """)
            # A tracer per case, as a tracer keeps the first node that it traces at a line.
            data_tracer = DataTracer(CheckerState())
            ast = _add_traces_of_targets(data_tracer, code)

            canonical_name = data_tracer.resolve_to_canonical_name_node(_get_used_name(ast))

            unpacked_names = ast.body[1].targets[0].elts
            unpacked_name = next(name for name in unpacked_names if name.name == used_name)
            assert canonical_name is unpacked_name, (unpacking, canonical_name)


class TestCanonicalNamesOfChainedTargets:
    """The canonical name of a target of a chained assignment (e.g., `b` in `a = b = foo()`), which each refer to the value."""

    def test_resolves_chained_targets_to_themselves(self) -> None:
        # Each case assigns a value to a chain of targets, and lists the name that is used.
        cases = [("a = b = foo()", "a"), ("a = b = foo()", "b"), ("d = foo()\nd['a'] = b = foo()", "b")]
        for assignment, used_name in cases:
            code = dedent("""
                __ASSIGNMENT__
                result = use(__USED_NAME__)
                """)
            # Replacing the placeholders after `dedent` keeps multi-line assignments from breaking its common indentation.
            code = code.replace("__ASSIGNMENT__", assignment)
            code = code.replace("__USED_NAME__", used_name)
            data_tracer = DataTracer(CheckerState())
            ast = _add_traces_of_targets(data_tracer, code)

            canonical_name = data_tracer.resolve_to_canonical_name_node(_get_used_name(ast))

            chained_targets = ast.body[-2].targets
            chained_target = next(target for target in chained_targets if getattr(target, "name", None) == used_name)
            assert canonical_name is chained_target, assignment

    def test_resolves_chained_aliases_to_the_assigned_name(self) -> None:
        for used_name in ["a", "b"]:
            code = dedent(f"""
                x = foo()
                a = b = x
                result = use({used_name})
                """)
            data_tracer = DataTracer(CheckerState())
            ast = _add_traces_of_targets(data_tracer, code)

            canonical_name = data_tracer.resolve_to_canonical_name_node(_get_used_name(ast))

            assert canonical_name is ast.body[0].targets[0], used_name


class TestNameResolutionAsTheTraceGrows:
    """
    A rule can resolve a name below the call that the checker visits, before the name's later assignments are traced.
    That resolution reads the incomplete trace, but it doesn't outlive it: once the later assignments are traced, the
    name resolves to the latest of them (#155).
    """

    def test_resolves_names_to_assignments_traced_after_an_earlier_resolution(self) -> None:
        # A read of the name, and a read of a column that has no trace of its own, and is resolved through the name.
        for read in ["data", 'data["a"]']:
            code = dedent(f"""
                data = foo()
                data = bar()
                result = use({read})
                """)
            ast = astroid.parse(code, apply_transforms=False)
            first_assignment, second_assignment, use_assignment = ast.body
            used_value = use_assignment.value.args[0]
            data_tracer = DataTracer(CheckerState())
            _ = data_tracer.add_trace(first_assignment.targets[0])
            early_value = data_tracer.resolve_to_assigned_value_node(used_value)
            # The precondition of this test: the read is resolved while only the first assignment is traced.
            assert early_value is first_assignment.value, read
            _ = data_tracer.add_trace(second_assignment.targets[0])

            value = data_tracer.resolve_to_assigned_value_node(used_value)

            assert value is second_assignment.value, read

    def test_releases_the_tracer_after_it_resolved_names(self) -> None:
        """Resolving names doesn't keep the tracer, or the nodes that it traced, alive."""
        code = dedent("""
            data = foo()
            result = use(data)
            """)
        data_tracer = DataTracer(CheckerState())
        ast = _add_traces_of_targets(data_tracer, code)
        _ = data_tracer.resolve_to_assigned_value_node(_get_used_name(ast))
        tracer_reference = weakref.ref(data_tracer)

        del data_tracer
        _ = gc.collect()

        assert tracer_reference() is None


class TestColumnKeysOfAttributes(DilleCheckerTestCase):
    """
    The key of an attribute of a traced name. An attribute that is a column (see `is_column_attribute`, e.g., `data.x1`)
    gets the key of the column's subscript (e.g., `data["x1"]`); other attributes have no key.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_returns_the_key_of_the_subscript_for_a_column_used_as_an_attribute(self) -> None:
        ast = _walk_column_source(
            self,
            steps="""
                selected = data["x2"]
                data.x1 = selected
                attribute = data.x1
                subscript = data["x1"]
                """,
        )
        assigned_attribute = find_node(ast.body, string_match("data.x1 = ")).targets[0]
        read_attribute = find_node(ast.body, string_match("attribute = ")).value
        subscript = find_node(ast.body, string_match("subscript = ")).value
        data_tracer = self.checker.state.data_tracer

        assigned_key = data_tracer.get_key(assigned_attribute)
        read_key = data_tracer.get_key(read_attribute)

        subscript_key = data_tracer.get_key(subscript)
        assert assigned_key == read_key == subscript_key == [("data", format_as_subscript("x1"))]

    def test_raises_for_an_attribute_that_is_not_a_column(self) -> None:
        ast = _walk_column_source(self, steps="shape = data.shape\n")
        attribute = find_node(ast.body, string_match("shape = ")).value

        with pytest.raises(DataTraceException):
            _ = self.checker.state.data_tracer.get_key(attribute)


class TestTracesOfColumnsAssignedAsAttributes(DilleCheckerTestCase):
    """The trace of a column that is assigned through either syntax (`data.x1 = ...` or `data["x1"] = ...`)."""

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_traces_assignments_through_either_syntax_in_one_trace(self) -> None:
        # Each case assigns the column `x1` twice, through either syntax.
        assignments = [
            dedent("""
                data["x1"] = first
                data.x1 = second
                """),
            dedent("""
                data.x1 = first
                data["x1"] = second
                """),
            dedent("""
                data.x1 = first
                data.x1 = second
                """),
        ]
        # The column is read through either syntax.
        reads = ["data.x1", 'data["x1"]']
        for assignment in assignments:
            for read in reads:
                steps = dedent("""
                    first = data["x2"]
                    second = data["x3"]
                    __ASSIGNMENTS__
                    used = __READ__
                    """)
                # Replacing the placeholders after `dedent` keeps the assignments from breaking its common indentation.
                steps = steps.replace("__ASSIGNMENTS__", assignment)
                steps = steps.replace("__READ__", read)
                ast = _walk_column_source(self, steps=steps)
                frame_target = find_node(ast.body, string_match("pandas.read_csv(")).targets[0]
                first_target = find_node(ast.body, string_match(" = first")).targets[0]
                second_target = find_node(ast.body, string_match(" = second")).targets[0]
                read_node = find_node(ast.body, string_match("used = ")).value
                data_tracer = self.checker.state.data_tracer

                column_key = data_tracer.get_singular_key(read_node)

                trace = data_tracer.get_trace_with_key(column_key)
                assert trace.get_properties_at(second_target) is first_target, (assignment, read)
                assert trace.get_properties_at(read_node) is second_target, (assignment, read)
                # The frame has no other sub-object, such as a trace of the attribute of its own.
                frame_keys = data_tracer.get_key(frame_target, include_sub_keys=True)
                assert frame_keys == [("data",), ("data", format_as_subscript("x1"))], (assignment, read)


def _add_traces_of_targets(data_tracer: DataTracer, code: str) -> nodes.Module:
    """Parse `code`, a sequence of assignments, and trace the targets of each assignment."""
    ast = astroid.parse(code, apply_transforms=False)
    for statement in ast.body:
        for target in statement.targets:
            _ = data_tracer.add_trace(target)
    return ast


def _walk_column_source(test_case: DilleCheckerTestCase, *, steps: str) -> nodes.Module:
    """
    Walks a script that loads the frame `data`, with the columns `x1`, `x2`, `x3`, `color` and `size`, and then runs
    `steps`, through the checker, and returns the walked AST. Whether an attribute is a column depends on the frame's
    columns, so the script loads a dataset.
    """
    source = dedent(f"""
        import pandas
        data_path = r"{get_dataset_path("mixed_dataset_with_missing_values")}"
        data = pandas.read_csv(data_path)
        """)
    source += dedent(steps)
    ast = astroid.parse(source)
    test_case.walk(ast)
    return ast


def _get_used_name(ast: nodes.Module) -> nodes.Name:
    """Return the name that is passed to the call in the last statement (e.g., `a` in `result = use(a)`)."""
    used_name = ast.body[-1].value.args[0]
    used_name = check_type(used_name, nodes.Name)
    return used_name
