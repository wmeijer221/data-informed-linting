import re
from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from tests.util.transformer_test_case import TransformerTestCase


class TestWellDefinedLoopUnroller(TransformerTestCase):
    def _transform(self, source: str) -> str:
        """Helper to transform source code using WellDefinedLoopUnroller."""
        transformer = WellDefinedLoopUnroller()
        return self._apply_transform(source, transformer)

    def get_var_pattern(self, infix):
        """Returns a regex pattern for a renamed variable with the given infix."""
        return rf"_dil_wdl_{infix}_\d+"

    def test_basic_unrolling(self):
        """Tests basic list unrolling."""
        source = """
for x in [1, 2]:
    print(x)
"""
        expectations = [
            ()
        ]




        transformed = self._transform(source)
        # Check if x is replaced and print is repeated
        assert re.search(rf"{self.get_var_pattern('x')} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('x')} = 2", transformed) is not None
        assert transformed.count("print") == 2

    def test_tuple_unpacking(self):
        """Tests unrolling with tuple unpacking."""
        source = """
for a, b in [(1, 2), (3, 4)]:
    print(a + b)
"""
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern('a')} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('b')} = 2", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('a')} = 3", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('b')} = 4", transformed) is not None
        assert transformed.count("print") == 2

    def test_dict_items(self):
        """Tests unrolling dict.items()."""
        source = """
d = {'k1': 1, 'k2': 2}
for k, v in d.items():
    print(k, v)
"""
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern('k')} = 'k1'", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('v')} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('k')} = 'k2'", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('v')} = 2", transformed) is not None

    def test_enumerate(self):
        """Tests unrolling with enumerate()."""
        source = """
items = ['a', 'b']
for i, val in enumerate(items):
    print(i, val)
"""
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern('i')} = 0", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('val')} = 'a'", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('i')} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('val')} = 'b'", transformed) is not None

    def test_pruning_modification(self):
        """Tests that sequences are NOT unrolled if they are potentially modified."""
        source = """
items = [1, 2]
items.append(3)
for x in items:
    print(x)
"""
        transformed = self._transform(source)
        # Should NOT be unrolled because of .append()
        assert "for x in items" in transformed

    def test_pruning_reassignment(self):
        """Tests that sequences are NOT unrolled if they are reassigned."""
        source = """
items = [1, 2]
items = get_other_items()
for x in items:
    print(x)
"""
        transformed = self._transform(source)
        # Should NOT be unrolled
        assert "for x in items" in transformed

    def test_range_unrolling(self):
        """Tests unrolling with range()."""
        source = "for i in range(2): print(i)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern('i')} = 0", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('i')} = 1", transformed) is not None

    def test_reversed_unrolling(self):
        """Tests unrolling with reversed()."""
        source = "for x in reversed([1, 2]): print(x)"
        transformed = self._transform(source)
        # Order should be 2, then 1
        matches = list(re.finditer(rf"{self.get_var_pattern('x')} = (\d+)", transformed))
        assert matches[0].group(1) == "2"
        assert matches[1].group(1) == "1"

    def test_sorted_unrolling(self):
        """Tests unrolling with sorted()."""
        source = "for x in sorted([2, 1]): print(x)"
        transformed = self._transform(source)
        # Order should be 1, then 2
        matches = list(re.finditer(rf"{self.get_var_pattern('x')} = (\d+)", transformed))
        assert matches[0].group(1) == "1"
        assert matches[1].group(1) == "2"

    def test_concatenation_unrolling(self):
        """Tests unrolling with list concatenation."""
        source = "for x in [1] + [2]: print(x)"
        transformed = self._transform(source)
        assert re.search(rf"{self.get_var_pattern('x')} = 1", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('x')} = 2", transformed) is not None

    def test_break_safety(self):
        """Tests that loops with break are NOT unrolled."""
        source = """
for x in [1, 2]:
    if x == 1:
        break
    print(x)
"""
        transformed = self._transform(source)
        assert "for x in [1, 2]:" in transformed

    def test_continue_safety(self):
        """Tests that loops with continue are NOT unrolled."""
        source = """
for x in [1, 2]:
    if x == 1:
        continue
    print(x)
"""
        transformed = self._transform(source)
        assert "for x in [1, 2]:" in transformed

    def test_unrolling_names(self):
        """Tests unrolling where the list elements are variable names."""
        source = """
a = SomeObject()
b = SomeObject()
q = [a, b]
for r in q:
    r.some_call()
"""
        transformed = self._transform(source)
        # We expect r to be replaced by unique names assigned to a and b
        assert re.search(rf"{self.get_var_pattern('r')} = a", transformed) is not None
        assert re.search(rf"{self.get_var_pattern('r')} = b", transformed) is not None
        assert ".some_call()" in transformed

    def test_nested_loops(self):
        """Tests unrolling of nested loops."""
        source = """
for x in [1, 2]:
    for y in [3, 4]:
        print(x, y)
"""
        transformed = self._transform(source)
        # Check that both x and y loops are unrolled
        assert "for x" not in transformed
        assert "for y" not in transformed
        assert transformed.count("print") == 4

    def test_deeply_nested_loops(self):
        """Tests unrolling of 3 levels of nested loops."""
        source = """
for x in [1, 2]:
    for y in [1]:
        for z in [1, 2, 3]:
            print(x, y, z)
"""
        transformed = self._transform(source)
        assert "for x" not in transformed
        assert "for y" not in transformed
        assert "for z" not in transformed
        assert transformed.count("print") == 6
