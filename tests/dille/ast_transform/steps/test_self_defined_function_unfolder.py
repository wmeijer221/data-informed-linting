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

    def get_var_pattern(self):
        """Returns a regex pattern for a renamed variable with the given infix."""
        return rf"_dil_sdf_\d+"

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
        transformed_source = self._transform(source)

        var = self.get_var_pattern()
        assert re.search(rf"{var} = x", transformed_source) is not None
        assert re.search(rf"{var} = 5", transformed_source) is not None
        assert re.search(rf"c = {var} \+ {var}", transformed_source) is not None
        assert re.search(rf"{var} = c", transformed_source) is not None
        assert re.search(rf"y = {var}", transformed_source) is not None

    def test_unfolding_complex_signature(self):
        """Tests unfolding with *args, **kwargs, and keyword-only defaults."""
        source = """
def complex_func(a, b=2, *args, c=3, **kwargs):
    res = a + b + c + sum(args)
    return res

x = 10
y = complex_func(x, 5, 1, 2, c=10, d=4, e=5)
"""
        transformed_source = self._transform(source)

        var = self.get_var_pattern()
        assert re.search(rf"{var} = x", transformed_source) is not None
        assert re.search(rf"{var} = 5", transformed_source) is not None
        assert re.search(rf"{var} = 10", transformed_source) is not None
        assert re.search(rf"{var} = \(1, 2\)", transformed_source) is not None
        assert re.search(rf"{var} = {{'d': 4, 'e': 5}}", transformed_source) is not None

        assert (
            re.search(
                rf"res = "
                + rf"{var} \+ "
                + rf"{var} \+ "
                + rf"{var} \+ "
                + rf"sum\({var}\)",
                transformed_source,
            )
            is not None
        )

    def test_unfolding_nested_calls(self):
        """Tests recursive unfolding of nested function calls."""
        source = """
def inner(x):
    return x * 2

def outer(y):
    z = inner(y)
    return z + 1

res = outer(8)
res = outer(5)
"""
        transformed_source = self._transform(source)
        # Verify unfolding of outer(5)
        var = self.get_var_pattern()
        assert re.search(rf"{var} = 5", transformed_source) is not None
        assert re.search(rf"{var} = {var}", transformed_source) is not None
        assert (
            re.search(rf"{var} = {var} \* 2", transformed_source) is not None
        )
        assert re.search(rf"z = {var}", transformed_source) is not None
        assert (
            re.search(rf"{var} = z \+ 1", transformed_source) is not None
        )
        assert re.search(rf"res = {var}", transformed_source) is not None

    def test_unfolding_pos_kw_only_args(self):
        """Tests unfolding with positional-only (/) and keyword-only (*) arguments."""
        source = """
def pos_kw_func(a, b, /, c, *, d, e=5):
    res = a + b + c + d + e
    return res

x = 10
y = pos_kw_func(1, 2, 3, d=4)
"""
        transformed_source = self._transform(source)

        var = self.get_var_pattern()
        assert re.search(rf"{var} = 1", transformed_source) is not None
        assert re.search(rf"{var} = 2", transformed_source) is not None
        assert re.search(rf"{var} = 3", transformed_source) is not None
        assert re.search(rf"{var} = 4", transformed_source) is not None
        assert re.search(rf"{var} = 5", transformed_source) is not None
        assert (
            re.search(
                rf"res = "
                + rf"{var} \+ "
                + rf"{var} \+ "
                + rf"{var} \+ "
                + rf"{var} \+ "
                + rf"{var}",
                transformed_source,
            )
            is not None
        )

    def test_unfolding_aug_assign(self):
        """Tests unfolding when the call is part of an augmented assignment (+=)."""
        source = """
def add_five(x):
    return x + 5

val = 10
val += add_five(val)
"""
        transformed_source = self._transform(source)

        var = self.get_var_pattern()
        assert re.search(rf"{var} = val", transformed_source) is not None
        assert (
            re.search(rf"{var} = {var} \+ 5", transformed_source) is not None
        )
        assert re.search(rf"val \+= {var}", transformed_source) is not None

    def test_unfolding_ann_assign(self):
        """Tests unfolding with type annotations (AnnAssign) and local variable hints."""
        source = """
def simple_func(x: int) -> int:
    y: int = x + 5
    return y

res: int = simple_func(10)
"""
        transformed_source = self._transform(source)

        # Check local variable renaming with type hint
        var = self.get_var_pattern()
        assert (
            re.search(rf"y: int = {var} \+ 5", transformed_source) is not None
        )
        # Check return value assignment with type hint
        assert re.search(rf"res: int = {var}", transformed_source) is not None
