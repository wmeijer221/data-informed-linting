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



#     def test_pruning_reassignment(self):
#         """Tests that sequences are NOT unrolled if they are reassigned."""
#         source = """
# items = [1, 2]
# items = get_other_items()
# for x in items:
#     print(x)
# """
#         transformed = self._transform(source)
#         # Should NOT be unrolled
#         assert "for x in items" in transformed

#     def test_range_unrolling(self):
#         """Tests unrolling with range()."""
#         source = "for i in range(2): print(i)"
#         transformed = self._transform(source)
#         assert re.search(rf"{self.get_var_pattern('i')} = 0", transformed) is not None
#         assert re.search(rf"{self.get_var_pattern('i')} = 1", transformed) is not None

#     def test_reversed_unrolling(self):
#         """Tests unrolling with reversed()."""
#         source = "for x in reversed([1, 2]): print(x)"
#         transformed = self._transform(source)
#         # Order should be 2, then 1
#         matches = list(re.finditer(rf"{self.get_var_pattern('x')} = (\d+)", transformed))
#         assert matches[0].group(1) == "2"
#         assert matches[1].group(1) == "1"

#     def test_sorted_unrolling(self):
#         """Tests unrolling with sorted()."""
#         source = "for x in sorted([2, 1]): print(x)"
#         transformed = self._transform(source)
#         # Order should be 1, then 2
#         matches = list(re.finditer(rf"{self.get_var_pattern('x')} = (\d+)", transformed))
#         assert matches[0].group(1) == "1"
#         assert matches[1].group(1) == "2"

#     def test_concatenation_unrolling(self):
#         """Tests unrolling with list concatenation."""
#         source = "for x in [1] + [2]: print(x)"
#         transformed = self._transform(source)
#         assert re.search(rf"{self.get_var_pattern('x')} = 1", transformed) is not None
#         assert re.search(rf"{self.get_var_pattern('x')} = 2", transformed) is not None

#     def test_break_safety(self):
#         """Tests that loops with break are NOT unrolled."""
#         source = """
# for x in [1, 2]:
#     if x == 1:
#         break
#     print(x)
# """
#         transformed = self._transform(source)
#         assert "for x in [1, 2]:" in transformed

#     def test_continue_safety(self):
#         """Tests that loops with continue are NOT unrolled."""
#         source = """
# for x in [1, 2]:
#     if x == 1:
#         continue
#     print(x)
# """
#         transformed = self._transform(source)
#         assert "for x in [1, 2]:" in transformed

#     def test_unrolling_names(self):
#         """Tests unrolling where the list elements are variable names."""
#         source = """
# a = SomeObject()
# b = SomeObject()
# q = [a, b]
# for r in q:
#     r.some_call()
# """
#         transformed = self._transform(source)
#         # We expect r to be replaced by unique names assigned to a and b
#         assert re.search(rf"{self.get_var_pattern('r')} = a", transformed) is not None
#         assert re.search(rf"{self.get_var_pattern('r')} = b", transformed) is not None
#         assert ".some_call()" in transformed

#     def test_nested_loops(self):
#         """Tests unrolling of nested loops."""
#         source = """
# for x in [1, 2]:
#     for y in [3, 4]:
#         print(x, y)
# """
#         transformed = self._transform(source)
#         # Check that both x and y loops are unrolled
#         assert "for x" not in transformed
#         assert "for y" not in transformed
#         assert transformed.count("print") == 4

#     def test_deeply_nested_loops(self):
#         """Tests unrolling of 3 levels of nested loops."""
#         source = """
# for x in [1, 2]:
#     for y in [1]:
#         for z in [1, 2, 3]:
#             print(x, y, z)
# """
#         transformed = self._transform(source)
#         assert "for x" not in transformed
#         assert "for y" not in transformed
#         assert "for z" not in transformed
#         assert transformed.count("print") == 6
