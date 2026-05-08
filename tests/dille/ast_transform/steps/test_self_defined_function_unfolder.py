"""Tests for AST transformations, specifically the SelfDefinedFunctionUnfolder."""

import re
import tempfile
import astroid

from dille.ast_transformation.transform import MLCodeTransformer


class TestSelfDefinedFunctionUnfolder:

    def get_var_pattern(self, infix):
        """Returns a regex pattern for a renamed variable with the given infix."""
        return rf"_dil_sdf_{infix}_\d+"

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
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=f.name)
            transformed_source = module.as_string()

            assert re.search(rf"{self.get_var_pattern('a')} = x", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('b')} = 5", transformed_source) is not None
            assert (
                re.search(
                    rf"{self.get_var_pattern('c')} = {self.get_var_pattern('a')} \+ {self.get_var_pattern('b')}",
                    transformed_source,
                )
                is not None
            )
            assert (
                re.search(rf"{self.get_var_pattern('return')} = {self.get_var_pattern('c')}", transformed_source)
                is not None
            )
            assert re.search(rf"y = {self.get_var_pattern('return')}", transformed_source) is not None

    def test_unfolding_complex_signature(self):
        """Tests unfolding with *args, **kwargs, and keyword-only defaults."""
        source = """
def complex_func(a, b=2, *args, c=3, **kwargs):
    res = a + b + c + sum(args)
    return res

x = 10
y = complex_func(x, 5, 1, 2, c=10, d=4, e=5)
"""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)
            temp_name = f.name

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=temp_name)
            transformed_source = module.as_string()

            assert re.search(rf"{self.get_var_pattern('a')} = x", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('b')} = 5", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('c')} = 10", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('args')} = \(1, 2\)", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('kwargs')} = {{'d': 4, 'e': 5}}", transformed_source) is not None

            assert (
                re.search(
                    rf"{self.get_var_pattern('res')} = "
                    + rf"{self.get_var_pattern('a')} \+ "
                    + rf"{self.get_var_pattern('b')} \+ "
                    + rf"{self.get_var_pattern('c')} \+ "
                    + rf"sum\({self.get_var_pattern('args')}\)",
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
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=f.name)
            transformed_source = module.as_string()

            # Verify unfolding of outer(5)
            assert re.search(rf"{self.get_var_pattern('y')} = 5", transformed_source) is not None
            assert (
                re.search(rf"{self.get_var_pattern('x')} = {self.get_var_pattern('y')}", transformed_source) is not None
            )
            assert (
                re.search(rf"{self.get_var_pattern('return')} = {self.get_var_pattern('x')} \* 2", transformed_source)
                is not None
            )
            assert (
                re.search(rf"{self.get_var_pattern('z')} = {self.get_var_pattern('return')}", transformed_source)
                is not None
            )
            assert (
                re.search(rf"{self.get_var_pattern('return')} = {self.get_var_pattern('z')} \+ 1", transformed_source)
                is not None
            )
            assert re.search(rf"res = {self.get_var_pattern('return')}", transformed_source) is not None

    def test_unfolding_pos_kw_only_args(self):
        """Tests unfolding with positional-only (/) and keyword-only (*) arguments."""
        source = """
def pos_kw_func(a, b, /, c, *, d, e=5):
    res = a + b + c + d + e
    return res

x = 10
y = pos_kw_func(1, 2, 3, d=4)
"""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=f.name)
            transformed_source = module.as_string()

            assert re.search(rf"{self.get_var_pattern('a')} = 1", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('b')} = 2", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('c')} = 3", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('d')} = 4", transformed_source) is not None
            assert re.search(rf"{self.get_var_pattern('e')} = 5", transformed_source) is not None
            assert (
                re.search(
                    rf"{self.get_var_pattern('res')} = "
                    + rf"{self.get_var_pattern('a')} \+ "
                    + rf"{self.get_var_pattern('b')} \+ "
                    + rf"{self.get_var_pattern('c')} \+ "
                    + rf"{self.get_var_pattern('d')} \+ "
                    + rf"{self.get_var_pattern('e')}",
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
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=f.name)
            transformed_source = module.as_string()

            assert re.search(rf"{self.get_var_pattern('x')} = val", transformed_source) is not None
            assert (
                re.search(rf"{self.get_var_pattern('return')} = {self.get_var_pattern('x')} \+ 5", transformed_source)
                is not None
            )
            assert re.search(rf"val \+= {self.get_var_pattern('return')}", transformed_source) is not None

    def test_unfolding_ann_assign(self):
        """Tests unfolding with type annotations (AnnAssign) and local variable hints."""
        source = """
def simple_func(x: int) -> int:
    y: int = x + 5
    return y

res: int = simple_func(10)
"""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as f:
            f.write(source)

            _ = MLCodeTransformer()

            module = astroid.parse(source, path=f.name)
            transformed_source = module.as_string()

            # Check local variable renaming with type hint
            assert (
                re.search(rf"{self.get_var_pattern('y')}: int = {self.get_var_pattern('x')} \+ 5", transformed_source)
                is not None
            )
            # Check return value assignment with type hint
            assert re.search(rf"res: int = {self.get_var_pattern('return')}", transformed_source) is not None
