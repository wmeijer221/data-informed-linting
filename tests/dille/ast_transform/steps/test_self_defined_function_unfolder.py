"""Tests for AST transformations, specifically the SelfDefinedFunctionUnfolder."""

import re

from dille.ast_transformation.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from tests.util.transformer_test_case import TransformerTestCase


class TestSelfDefinedFunctionUnfolder(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using SelfDefinedFunctionUnfolder."""
        transformer = SelfDefinedFunctionUnfolder()
        transformed_code = self._apply_transform(source, transformer)
        return transformed_code

    def _get_var_pattern(self):
        """Returns a regex pattern for a renamed variable with the given infix."""
        return rf"_dil_sdf_\d+"

    def _test_line_count(self, source: str, expected_line_count: int):
        """
        Helper method to test the expected line count.
        Note  to self: the expected line count is equal to the number of lines
        in the SDF plus the number of passed method arguments (excluding names),
        plus any other statement in the script.
        """
        line_count = sum(
            [1 for line in source.splitlines()
             if len(line.strip()) > 0]
        )
        assert line_count == expected_line_count

    def _test_statement_order_exactly_once(self, source: str, *statements: str):
        """
        Utility script that tests the order of two statements,
        which are separated by arbitrarytext (including new lines),
        such that this order appears exactly once.
        """

        # Check the uniqueness of the individual statements.
        var = self._get_var_pattern()
        for statement in statements:
            # This is replaced, because group 1 doesn't exist.
            unique_statement = statement.replace(r'\1', rf"{var}")
            find = re.findall(unique_statement, source)
            assert len(find) == 1, unique_statement

        # Test order
        ord_regex = rf".*".join(statements)
        find = re.findall(ord_regex, source, re.DOTALL)
        assert len(find) == 1, ord_regex

    def test_unfolding_basic(self):
        """Tests basic function unfolding with local variable renaming."""
        source = """
def my_func(a, b=2):
    c = a + b
    return c

x = 10
y = my_func(x, b=5)
print(y)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=7)

        var = self._get_var_pattern()
        expectations = [
            # Unchanged.
            (rf"x = 10", rf"y = {var}"),
            (rf"y = {var}", rf"print\(y\)"),

            # parameter assignments
            (rf"({var}) = x", rf"c = \1 \+ {var}"),
            (rf"({var}) = 5", rf"c = {var} \+ \1"),

            # Body
            (rf"c = {var} \+ {var}", rf"{var} = c"),

            # Return
            (rf"({var}) = c", rf"y = \1")
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)

    def test_unfolding_complex_signature(self):
        """Tests unfolding with *args, **kwargs, and keyword-only defaults."""
        source = """
def complex_func(a, b=2, *args, c=3, **kwargs):
    res = a + b + c + sum(args)
    return res

x = 10
y = complex_func(x, 5, 1, 2, c=10, d=4, e=5)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=9)

        var = self._get_var_pattern()
        expectations = [
            # Unchanged.
            (rf"x = 10", rf"y = {var}"),

            # parameter assignments
            ("x = 10", rf"{var} = x", rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"y = {var}"),
            ("x = 10", rf"{var} = 5", rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"y = {var}"),
            ("x = 10", rf"{var} = \(1, 2\)", rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"y = {var}"),
            ("x = 10", rf"{var} = 10", rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"y = {var}"),
            ("x = 10", rf"{var} = {{'d': 4, 'e': 5}}", rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"y = {var}"),

            # Body
            (rf"({var}) = x", rf"res = \1 \+ {var} \+ {var} \+ sum\({var}\)"),
            (rf"({var}) = 5", rf"res = {var} \+ \1 \+ {var} \+ sum\({var}\)"),
            (rf"({var}) = 10", rf"res = {var} \+ {var} \+ \1 \+ sum\({var}\)"),
            (rf"({var}) = \(1, 2\)", rf"res = {var} \+ {var} \+ {var} \+ sum\(\1\)"),

            # Return
            (rf"res = {var} \+ {var} \+ {var} \+ sum\({var}\)", rf"({var}) = res", rf"y = \1")
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)

    def test_unfolding_nested_calls(self):
        """Tests recursive unfolding of nested function calls."""
        source = """
def inner(x):
    return x * 2

def outer(y):
    z = inner(y)
    return z + 1

res = outer(8)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=6)

        var = self._get_var_pattern()
        expectations = [
            (rf"res = {var}",),

            # Body
            # Assigns follwed by outer
            (rf"({var}) = 8", rf"{var} = \1\n", rf"{var} = z \+ 1"),
            # Assign, followed by inner
            (rf"{var} = 8", rf"({var}) = {var}\n", rf"{var} = \1 \* 2"),
            # Inner followed by outer and return
            (rf"{var} = {var} \* 2", rf"z = {var}", rf"{var} = z \+ 1", rf"res = {var}"),
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)

    def test_unfolding_pos_kw_only_args(self):
        """Tests unfolding with positional-only (/) and keyword-only (*) arguments."""
        source = """
def pos_kw_func(a, b, /, c, *, d, e=5):
    res = a + b + c + d + e
    return res

x = 10
y = pos_kw_func(1, 2, 3, d=4)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=9)

        var = self._get_var_pattern()
        expectations = [
            # Unaffected
            (rf"x = 10", rf"y = {var}"),

            # Param assigns
            (rf"({var}) = 1", rf"res = \1 \+ {var} \+ {var} \+ {var} \+ {var}"),
            (rf"({var}) = 2", rf"res = {var} \+ \1 \+ {var} \+ {var} \+ {var}"),
            (rf"({var}) = 3", rf"res = {var} \+ {var} \+ \1 \+ {var} \+ {var}"),
            (rf"({var}) = 4", rf"res = {var} \+ {var} \+ {var} \+ \1 \+ {var}"),
            (rf"({var}) = 5", rf"res = {var} \+ {var} \+ {var} \+ {var} \+ \1"),

            # Return
            (rf"res = {var} \+ {var} \+ {var} \+ {var} \+ {var}", rf"({var}) = res", rf"y = \1")
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)

    def test_unfolding_aug_assign(self):
        """Tests unfolding when the call is part of an augmented assignment (+=)."""
        source = """
def add_five(x):
    return x + 5

val = 10
val += add_five(val)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=4)

        var = self._get_var_pattern()
        expectations = [
            # Unaffected
            (rf"val = 10", rf"val \+= {var}"),

            # Param assigns + body
            (rf"({var}) = val", rf"{var} = \1 \+ 5"),

            # Return
            (rf"({var}) = {var} \+ 5", rf"val \+= \1"),
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)

    def test_unfolding_ann_assign(self):
        """Tests unfolding with type annotations (AnnAssign) and local variable hints."""
        source = """
def simple_func(x: int) -> int:
    y: int = x + 5
    return y

res: int = simple_func(10)
"""
        transformed = self._transform(source)
        self._test_line_count(transformed, expected_line_count=4)

        var = self._get_var_pattern()
        expectations = [
            # Param assigns + body
            (rf"({var}) = 10", rf"y: int = \1 \+ 5", rf"{var} = y"),

            # return
            (rf"({var}) = y", rf"res: int = \1")
        ]

        for statements in expectations:
            self._test_statement_order_exactly_once(transformed, *statements)
