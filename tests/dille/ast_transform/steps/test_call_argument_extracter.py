import re

from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor

from tests.util.transformer_test_case import TransformerTestCase
from tests.resources.resource_management import load_data_based_script


class TestCallArgumentExtractor(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using CallArgumentExtractor."""
        transformer = CallArgumentExtractor()
        return self._apply_transform(source, transformer)

    def test_basic_extraction(self):
        """Tests extraction of a constant argument."""
        source = "f(1)"
        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*f\(\1\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_nested_call_extraction(self):
        """Tests recursive extraction of nested calls."""
        source = "f(g(1))"
        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 3

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*g\(\1\)",
            rf"({var}) = g\({var}\).*f\(\1\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_keyword_extraction(self):
        """Tests extraction of keyword arguments."""
        source = "f(x=1)"
        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*f\(x=\1\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_mixed_arguments(self):
        """Tests that Name arguments are NOT extracted while others are."""
        source = "f(a, 1, b=2, c=d)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 3

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*f\(a, \1, b={var}, c=d\)",
            rf"({var}) = 2.*f\(a, {var}, b=\1, c=d\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_ann_assign_extraction(self):
        """Tests extraction in AnnAssign."""
        source = "x: int = f(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*f\(\1\)",
            rf"x: int = f\({var}\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_aug_assign_extraction(self):
        """Tests extraction in AugAssign."""
        source = "x += f(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*f\(\1\)",
            rf"x \+= f\({var}\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_attribute_call_extraction(self):
        """Tests extraction in a method call on an attribute."""
        source = "obj.method(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            rf"({var}) = 1.*obj.method\(\1\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def test_elaborate_script(self):
        """Tests extraction across a multi-line script."""
        source = """
a = f(g(1), h(2))[q(a='A')]
obj.method(x, i(3))
x = 10
f(x)
"""
        transformed = self._transform(source)
        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 11

        var = self._get_var_pattern()

        expecations = [
            # Primitives line 1
            rf"({var}) = 'A'.*q\(a=\1\)",
            rf"({var}) = 2.*h\(\1\)",
            rf"({var}) = 1.*g\(\1\)",
            # Nested statements line 1
            rf"({var}) = g\({var}\).*f\(\1, {var}\)",
            rf"({var}) = h\({var}\).*f\({var}, \1\)",

            # statements line 2
            rf"({var}) = 3.*i\(\1\)",
            rf"({var}) = i\({var}\).*obj\.method\(x, \1\)",

            # Unaffected lines
            rf"x = 10",
            rf"f\(x\)"
        ]

        for exp in expecations:
            find = re.findall(exp, transformed, re.DOTALL)
            assert len(find) == 1, exp

    def _get_var_pattern(self):
        """Returns a regex pattern for a renamed variable."""
        return r"_dil_cae_\d+"

    def _test_statement_order_exactly_once(self, source: str, first_statement: str, second_statement: str):
        """
        Utility script that tests the order of two statements,
        which are separated by arbitrarytext (including new lines),
        such that this order appears exactly once.
        """
        # TODO: use this in the tests.
        ord_regex = rf"{first_statement}.*{second_statement}"
        find = re.findall(ord_regex, source, re.DOTALL)
        assert len(find) == 1, ord_regex
