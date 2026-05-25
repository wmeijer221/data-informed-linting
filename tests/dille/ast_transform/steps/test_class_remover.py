from dille.ast_transformation.steps.class_remover import ClassRemover

from tests.util.transformer_test_case import TransformerTestCase


class TestChainSplitter(TransformerTestCase):
    def _transform(self, source: str) -> str:
        transformer = ClassRemover()
        return self._apply_transform(source, transformer)

    def test_class_remover(self):
        code = """
class MyClass:
    def __init__(self):
        pass

def my_func():
    return 1

x = 10
    """
        module = self._transform(code)

        # astroid as_string() output might differ in spacing
        expected = """
def my_func():
    return 1
x = 10
    """
        assert module.strip() == expected.strip()
