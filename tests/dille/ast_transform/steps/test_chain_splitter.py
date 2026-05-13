import astroid
import re
from dille.ast_transformation.steps.chain_splitter import ChainSplitter
from tests.util.transformer_test_case import TransformerTestCase

class TestChainSplitter(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using ChainSplitter."""
        transformer = ChainSplitter()
        return self._apply_transform(source, transformer)

    def get_var_pattern(self):
        """Returns a regex pattern for a renamed variable."""
        return r"_dil_cs_\d+"

    def test_attribute_chain(self):
        """Tests that pure attribute chains are NOT split (as per original logic)."""
        source = "x = a.b.c.d"
        transformed = self._transform(source)
        assert "x = a.b.c.d" in transformed

    def test_call_chain(self):
        """Tests splitting of function call chains."""
        source = "x = f().g().h()"
        transformed = self._transform(source)
        # Should be: _cs_0 = f(); _cs_1 = _cs_0.g(); x = _cs_1.h()
        assert re.search(rf"{self.get_var_pattern()} = f\(\)", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = {self.get_var_pattern()}\.g\(\)", transformed) is not None
        assert re.search(rf"x = {self.get_var_pattern()}\.h\(\)", transformed) is not None

    def test_subscript_chain(self):
        """Tests splitting of subscript chains."""
        source = "x = q[1][2][3]"
        transformed = self._transform(source)
        # Should be recursive: _cs_1 = q[1]; _cs_0 = _cs_1[2]; x = _cs_0[3]
        assert re.search(rf"{self.get_var_pattern()} = q\[1\]", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = {self.get_var_pattern()}\[2\]", transformed) is not None
        assert re.search(rf"x = {self.get_var_pattern()}\[3\]", transformed) is not None

    def test_mixed_chain(self):
        """Tests mixed attributes, calls, and subscripts."""
        source = "x = q[1].f().a"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = q\[1\]", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = {self.get_var_pattern()}\.f\(\)", transformed) is not None
        assert re.search(rf"x = {self.get_var_pattern()}\.a", transformed) is not None

    def test_standalone_expr(self):
        """Tests that standalone expressions are split if they contain calls/subscripts."""
        source = "q[1].scatter([1], [2])"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = q\[1\]", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()}\.scatter", transformed) is not None
