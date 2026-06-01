import re
from dille.ast_transformation.transformers.chain_splitter import ChainSplitter
from tests.util.transformer_test_case import TransformerTestCase
from tests.util.transformer_test_case import TransformerTestCase
from tests.dille.ast_transform.steps.util import assert_line_count_equals, assert_statement_order_exactly_once


class TestChainSplitter(TransformerTestCase):
    TRANSFORMER_TYPE = ChainSplitter

    def get_var_pattern(self):
        """Returns a regex pattern for a renamed variable."""
        return r"__dille_chain_\d+"

    def test_attribute_chain(self):
        """Tests that pure attribute chains are NOT split (as per original logic)."""
        source = "x = a.b.c.d"
        transformed = self._transform(source)
        assert "x = a.b.c.d" == transformed.strip()

    def test_call_chain(self):
        """Tests splitting of function call chains."""
        source = "x = f().g().h()"
        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=3)

        var = self.get_var_pattern()
        expected = [
            (rf"({var}) = f\(\)", rf"{var} = \1\.g\(\)"),
            (rf"({var}) = {var}\.g\(\)", r"x = \1\.h\(\)"),
        ]

        for statement in expected:
            assert_statement_order_exactly_once(transformed, var, *statement)

    def test_subscript_chain(self):
        """Tests splitting of subscript chains."""
        source = "x = q[1][2][3]"
        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=3)

        var = self.get_var_pattern()
        expected = [
            (rf"({var}) = q\[1\]", rf"{var} = \1\[2\]"),
            (rf"({var}) = {var}\[2\]", r"x = \1\[3\]"),
        ]

        for statement in expected:
            assert_statement_order_exactly_once(transformed, var, *statement)

    def test_mixed_chain(self):
        """Tests mixed attributes, calls, and subscripts."""
        source = "x = q[1].f().a"
        transformed = self._transform(source)

        assert_line_count_equals(transformed, expected_line_count=3)

        var = self.get_var_pattern()
        expected = [
            (rf"({var}) = q\[1\]", rf"{var} = \1\.f\(\)"),
            (rf"({var}) = {var}\.f\(\)", r"x = \1\.a"),
        ]

        for statement in expected:
            assert_statement_order_exactly_once(transformed, var, *statement)

    def test_standalone_expr(self):
        """Tests that standalone expressions are split if they contain calls/subscripts."""
        source = "q[1].scatter([1], [2])"

        transformed = self._transform(source)
        assert_line_count_equals(transformed, expected_line_count=2)

        var = self.get_var_pattern()
        expected = [(rf"({var}) = q\[1\]", r"\1\.scatter\(\[1\], \[2\]\)")]

        for statement in expected:
            assert_statement_order_exactly_once(transformed, var, *statement)

    # TODO: Fix the bug that this test case evaluates.
    # def test_untouched_nested_functions(self):
    #     """Tests that standalone expressions are split if they contain calls/subscripts."""
    #     source = "y = q.f(p.g(x), r.a.b, t.X[1:2])"

    #     transformed = self._transform(source)
    #     assert transformed.strip() == source
