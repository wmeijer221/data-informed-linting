import re

from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller

from tests.util.transformer_test_case import TransformerTestCase
from tests.dille.   ast_transform.steps.util import assert_line_count_equals, assert_statement_order_exactly_once, assert_statement_order_exactly_n_times


class TestWellDefinedLoopUnroller(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using WellDefinedLoopUnroller."""
        transformer = WellDefinedLoopUnroller()
        return self._apply_transform(source, transformer)

    def get_var_pattern(self):
        """Returns a regex pattern for a renamed variable with the given infix."""
        return rf"_dil_wdl_\d+"

    def test_unroll_assigned_list(self):
        source = """
test_list = [1, 2, 3]
for test_element in test_list:
    print(test_element)
"""
        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=7)

        expectations = [
            # Unchanged
            (rf'test_list = \[1, 2, 3\]',),
            # Assign order
            (rf'test_element = {i}' for i in [1, 2, 3]),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element = \d+",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, 3, "", *statements)

        expectations = [
            rf"test_element = {i}(?:(?!test_element =).)*print\(test_element\)" for i in [1, 2, 3]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_unroll_assigned_tuple(self):
        source = """
test_tuple = (1, 2, 3)
for test_element in test_tuple:
    print(test_element)
"""
        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=7)

        expectations = [
            # Unchanged
            (rf'test_tuple = \(1, 2, 3\)',),
            # Assign order
            (rf'test_element = {i}' for i in [1, 2, 3]),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element = \d+",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, 3, "", *statements)

        expectations = [
            rf"test_element = {i}(?:(?!test_element =).)*print\(test_element\)" for i in [1, 2, 3]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_unroll_assigned_dict(self):
        source = """
test_dict = {'a': 1, 'b': 2, 'c': 3}
for test_element_key in test_dict:
    print(test_element_key)
"""
        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=7)

        expectations = [
            # Unchanged
            (rf"test_dict = {{'a': 1, 'b': 2, 'c': 3}}",),
            # Assign order
            (rf'test_element_key = {i}' for i in ["'a'", "'b'", "'c'"]),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element_key = '\w'",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, 3, "", *statements)

        expectations = [
            rf"test_element_key = {i}(?:(?!test_element_key =).)*print\(test_element_key\)" for i in ["'a'", "'b'", "'c'"]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_unroll_assigned_dict_items(self):
        source = """
test_dict = {'a': 1, 'b': 2, 'c': 3}
for test_element_key, test_element_value in test_dict.items():
    print(test_element_key, test_element_value)
"""
        transformed = self._transform(source)
        # 10 = 2 * 3 (assignments) + 3 (body) + 1 (test_dict line)
        assert_line_count_equals(transformed, expected_line_count=10)

        expectations = [
            # Unchanged
            (rf"test_dict = {{'a': 1, 'b': 2, 'c': 3}}",),
            # Assign order
            (rf'test_element_key = {i}' for i in ["'a'", "'b'", "'c'"]),
            (rf'test_element_value = {i}' for i in [1, 2, 3]),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element_key = '\w'",),
            (rf"test_element_value = \d",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, 3, "", *statements)

        expectations = [
            *[rf"test_element_key = {i}(?:(?!test_element_key =).)*print\(test_element_key, test_element_value\)" for i in ["'a'", "'b'", "'c'"]],
            *[rf"test_element_value = {i}(?:(?!test_element_value =).)*print\(test_element_key, test_element_value\)" for i in [1, 2, 3]]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_enumerate(self):
        source = """
test_list = ['a', 'b', 'c']
for test_idx, test_element in enumerate(test_list):
    print(test_idx, test_element)
"""
        transformed = self._transform(source)
        self._test_enumerate(transformed, start=0)

    def test_enumerate_with_start(self):
        source = """
test_list = ['a', 'b', 'c']
for test_idx, test_element in enumerate({config}):
    print(test_idx, test_element)
"""
        start_value = 5
        configs = [
            f'test_list, start={start_value}',
            f'test_list, {start_value}',
            f'iterable=test_list, start={start_value}',
        ]

        for config in configs:
            parameterized_source = source.format(config=config)
            transformed = self._transform(parameterized_source)
            self._test_enumerate(transformed, start=start_value)

    def _test_enumerate(self, transformed, start: int):
        # 10 = 2 * 3 (assignments) + 3 (body) + 1 (test_dict line)
        assert_line_count_equals(transformed, expected_line_count=10)

        entry_count = 3
        indices = [i + start for i in range(entry_count)]

        expectations = [
            # Unchanged
            (rf"test_list = \['a', 'b', 'c'\]",),
            # Assign order
            (rf'test_element = {i}' for i in ["'a'", "'b'", "'c'"]),
            (rf'test_idx = {i}' for i in indices),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element = '\w'",),
            (rf"test_idx = \d",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, entry_count, "", *statements)

        expectations = [
            *[rf"test_element = {i}(?:(?!test_element =).)*print\(test_idx, test_element\)" for i in ["'a'", "'b'", "'c'"]],
            *[rf"test_idx = {i}(?:(?!test_idx =).)*print\(test_idx, test_element\)" for i in indices]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_range(self):
        source = """
for test_element in range(3):
    print(test_element)
"""
        # There's no need to use configs, as range only
        # allows positional arguments.
        transformed = self._transform(source)

        # 6 = 3 (assignments) + 3 (body)
        assert_line_count_equals(transformed, expected_line_count=6)

        entry_count = 3
        indices = [i for i in range(entry_count)]

        expectations = [
            # Assign order
            (rf'test_element = {i}' for i in indices),
        ]
        for statements in expectations:
            assert_statement_order_exactly_once(transformed, "", *statements)

        expectations: list = [
            (rf"test_element = \d",),
        ]
        for statements in expectations:
            assert_statement_order_exactly_n_times(transformed, entry_count, "", *statements)

        expectations = [
            *[rf"test_element = {i}(?:(?!test_element =).)*print\(test_element\)" for i in indices]
        ]
        for statements in expectations:
            find = re.findall(statements, transformed, re.DOTALL)
            assert len(find) == 1, statements

    def test_zip(self):
        source = """
{assignments}
for {eles} in zip({sources}):
    print({eles})
"""
        max_n_lists = 3
        for n in range(max_n_lists):
            n_lists = n + 1
            n_elements_in_list = 3

            # Build the source code
            list_vars = [f"test_list_{i}" for i in range(n_lists)]
            assignment = "\n".join(f"{list_var} = [" + ", ".join(str(i * j)
                                   for i in range(1, n_elements_in_list + 1)) + "]" for j, list_var in enumerate(list_vars, start=1))
            tuple_vars = ", ".join([f'test_ele_{i}' for i in range(n_lists)])
            list_vars = ", ".join(list_vars)
            parameterized_source = source.format(assignments=assignment, eles=tuple_vars, sources=list_vars)

            transformed = self._transform(parameterized_source)
            expected_line_count = n_lists + (1 + n_lists) * n_elements_in_list
            assert_line_count_equals(transformed, expected_line_count)

            # Evaluation of the transformed source
            list_vars = [f'test_list_{i}' for i in range(n_lists)]
            ele_vars = [f'test_ele_{i}' for i in range(n_lists)]
            lists_with_elements = [[(i + 1) * (j + 1) for i in range(n_elements_in_list)] for j in range(n_lists)]
            str_lists_with_elements = [str(list_def).replace("[", r"\[").replace("]", r"\]")
                                       for list_def in lists_with_elements]

            # List assignments
            expectations = [
                (rf"{list_var} = {str(str_list_def)}",) for list_var, str_list_def in zip(list_vars, str_lists_with_elements)
            ]
            # Statement order; s.t. the first element in a single list is assigned before the second, etc.
            for ele_var, list_elements in zip(ele_vars, lists_with_elements):
                new_expectations = [(rf"{ele_var} = {str(list_ele)}",) for list_ele in list_elements]
                expectations.extend(new_expectations)

            for statements in expectations:
                assert_statement_order_exactly_once(transformed, "", *statements)

            # element assignments.
            expectations = [
                (rf"{ele_var} = \d+",) for ele_var in ele_vars
            ]
            expected_count = n_elements_in_list
            for statements in expectations:
                assert_statement_order_exactly_n_times(transformed, expected_count, "", *statements)

            # element assignment order w.r.t. unwraped body
            expectations = list()
            concat_ele_vars = ", ".join(ele_vars)
            for ele_var, list_elements in zip(ele_vars, lists_with_elements):
                new_expectations = [rf"{ele_var} = {i}(?:(?!{ele_var} =).)*print\({concat_ele_vars}\)" for i in list_elements]
                expectations.extend(new_expectations)

            for statements in expectations:
                find = re.findall(statements, transformed, re.DOTALL)
                assert len(find) == 1, statements

    def test_nested_loop(self):
        max_n_nested_loops = 3
        number_of_elements_in_list = 3

        for n_loops in range(2, max_n_nested_loops + 1):
            # Builds script.
            lists_with_elements = [[(i * j) for i in range(1, number_of_elements_in_list + 1)] for j in range(1, n_loops + 1)]
            lists_with_elements_str = [str(ele) for ele in lists_with_elements]
            list_var_names = [f'test_list_{i}' for i in range(n_loops)]
            list_ele_names = [f'test_ele_{i}' for i in range(n_loops)]
            source = "\n".join(f"{list_var_names[i]} = {lists_with_elements_str[i]}" for i in range(n_loops)) + "\n"
            for i in range(n_loops):
                source += f"{"    " * i}for {list_ele_names[i]} in {list_var_names[i]}:\n"
                source += f"{"    " * (i + 1)}print({list_ele_names[i]})\n"
            all_list_eles = ", ".join(ele for ele in list_ele_names)
            source += f"{"    " * n_loops}print({all_list_eles})\n"

            # Makes list references regex-friendly.
            lists_with_elements_str = [ele.replace("[", r"\[").replace("]", r"\]") for ele in lists_with_elements_str]

            transformed = self._transform(source)

            # Valides script.
            expected_line_count = (
                # list assignments.
                n_loops
                # list element assignments + the print statements.
                + sum(
                    2 * (number_of_elements_in_list ** k)
                    for k in range(1, n_loops + 1)
                )
                # extra print statements in the inner-most loops.
                + (number_of_elements_in_list**n_loops))
            assert_line_count_equals(transformed, expected_line_count)

            for i in range(n_loops):
                # Assigning specific value to the var.
                expectations = [
                    rf"{var_ele} = {val}(?:(?!{var_ele} =).)*print\({var_ele}\)" for var_ele, val in zip(list_ele_names, lists_with_elements[i])
                ]
                for l, statement in enumerate(expectations):
                    expected_count = number_of_elements_in_list ** l
                    find = re.findall(statement, transformed, re.DOTALL)
                    assert len(find) == expected_count, statement

                # Total assignments to a var.
                expectations = [
                    rf"{var_ele} = \d+(?:(?!{var_ele} =).)*print\({var_ele}\)" for var_ele in list_ele_names
                ]
                for l, statement in enumerate(expectations, start=1):
                    expected_count = number_of_elements_in_list ** l
                    find = re.findall(statement, transformed, re.DOTALL)
                    assert len(find) == expected_count, statement

                statement = ", ".join(list_ele_names)
                statement = rf"print\({statement}\)"
                find = re.findall(statement, transformed)
                expected = number_of_elements_in_list ** n_loops
                assert len(find) == expected, statement
