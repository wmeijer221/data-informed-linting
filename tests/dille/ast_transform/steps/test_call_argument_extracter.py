import re

from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor

from tests.util.transformer_test_case import TransformerTestCase
from tests.dille.ast_transform.steps.util import assert_statement_order_exactly_once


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
            (rf"({var}) = 1", rf"f\(\1\)")
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_nested_call_extraction(self):
        """Tests recursive extraction of nested calls."""
        source = "f(g(1))"
        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 3

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"g\(\1\)"),
            (rf"({var}) = g\({var}\)", rf"f\(\1\)")
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_keyword_extraction(self):
        """Tests extraction of keyword arguments."""
        source = "f(x=1)"
        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"f\(x=\1\)")
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_mixed_arguments(self):
        """Tests that Name arguments are NOT extracted while others are."""
        source = "f(a, 1, b=2, c=d)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 3

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"f\(a, \1, b={var}, c=d\)"),
            (rf"({var}) = 2", rf"f\(a, {var}, b=\1, c=d\)")
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_ann_assign_extraction(self):
        """Tests extraction in AnnAssign."""
        source = "x: int = f(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"f\(\1\)"),
            (rf"x: int = f\({var}\)",)
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_aug_assign_extraction(self):
        """Tests extraction in AugAssign."""
        source = "x += f(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"f\(\1\)"),
            (rf"x \+= f\({var}\)",)
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def test_attribute_call_extraction(self):
        """Tests extraction in a method call on an attribute."""
        source = "obj.method(1)"

        transformed = self._transform(source)

        line_count = sum([1 for line in transformed.splitlines() if len(line.strip()) > 0])
        assert line_count == 2

        var = r"_dil_cae_\d+"
        expecations = [
            (rf"({var}) = 1", rf"obj.method\(\1\)")
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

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
            (rf"({var}) = 'A'", rf"q\(a=\1\)"),
            (rf"({var}) = 2", rf"h\(\1\)"),
            (rf"({var}) = 1", rf"g\(\1\)"),
            # Nested statements line 1
            (rf"({var}) = g\({var}\)", rf"f\(\1, {var}\)"),
            (rf"({var}) = h\({var}\)", rf"f\({var}, \1\)"),

            # statements line 2
            (rf"({var}) = 3", rf"i\(\1\)"),
            (rf"({var}) = i\({var}\)", rf"obj\.method\(x, \1\)"),

            # Unaffected lines
            (rf"x = 10",),
            (rf"f\(x\)",)
        ]

        for statements in expecations:
            assert_statement_order_exactly_once(transformed, var, *statements)

    def _get_var_pattern(self):
        """Returns a regex pattern for a renamed variable."""
        return r"_dil_cae_\d+"
