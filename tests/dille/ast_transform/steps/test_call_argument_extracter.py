import astroid
import re
from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor
from tests.util.transformer_test_case import TransformerTestCase

class TestCallArgumentExtractor(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using CallArgumentExtractor."""
        transformer = CallArgumentExtractor()
        return self._apply_transform(source, transformer)

    def get_var_pattern(self):
        """Returns a regex pattern for a renamed variable."""
        return r"_dil_cae_\d+"

    def test_basic_extraction(self):
        """Tests extraction of a constant argument."""
        source = "f(1)"
        transformed = self._transform(source)
        # Should be: _dil_cae_0 = 1; f(_dil_cae_0)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"f\({self.get_var_pattern()}\)", transformed) is not None

    def test_nested_call_extraction(self):
        """Tests recursive extraction of nested calls."""
        source = "f(g(1))"
        transformed = self._transform(source)
        # Should be: _dil_cae_0 = 1; _dil_cae_1 = g(_dil_cae_0); f(_dil_cae_1)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = g\({self.get_var_pattern()}\)", transformed) is not None
        assert re.search(rf"f\({self.get_var_pattern()}\)", transformed) is not None

    def test_keyword_extraction(self):
        """Tests extraction of keyword arguments."""
        source = "f(x=1)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"f\(x={self.get_var_pattern()}\)", transformed) is not None

    def test_mixed_arguments(self):
        """Tests that Name arguments are NOT extracted while others are."""
        source = "f(a, 1, b=2, c=d)"
        transformed = self._transform(source)
        # a and d should NOT be extracted
        assert re.search(rf"f\(a, {self.get_var_pattern()}, b={self.get_var_pattern()}, c=d\)", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = 2", transformed) is not None

    def test_ann_assign_extraction(self):
        """Tests extraction in AnnAssign."""
        source = "x: int = f(1)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"x: int = f\({self.get_var_pattern()}\)", transformed) is not None

    def test_aug_assign_extraction(self):
        """Tests extraction in AugAssign."""
        source = "x += f(1)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"x \+= f\({self.get_var_pattern()}\)", transformed) is not None

    def test_attribute_call_extraction(self):
        """Tests extraction in a method call on an attribute."""
        source = "obj.method(1)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"obj\.method\({self.get_var_pattern()}\)", transformed) is not None

    def test_elaborate_script(self):
        """Tests extraction across a multi-line script."""
        source = """
a = f(g(1), h(2))
obj.method(x, i(3))
x = 10
f(x)
"""
        transformed = self._transform(source)
        # Verify first line
        assert re.search(rf"{self.get_var_pattern()} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = g\({self.get_var_pattern()}\)", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = 2", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = h\({self.get_var_pattern()}\)", transformed) is not None
        assert re.search(rf"a = f\({self.get_var_pattern()}, {self.get_var_pattern()}\)", transformed) is not None
        
        # Verify second line
        assert re.search(rf"{self.get_var_pattern()} = 3", transformed) is not None
        assert re.search(rf"{self.get_var_pattern()} = i\({self.get_var_pattern()}\)", transformed) is not None
        assert re.search(rf"obj\.method\(x, {self.get_var_pattern()}\)", transformed) is not None
        
        # Verify the rest remains intact
        assert "x = 10" in transformed
        assert "f(x)" in transformed
