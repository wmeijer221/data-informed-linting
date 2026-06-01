from dille.ast_transformation.transformers.class_remover import ClassRemover

from tests.util.transformer_test_case import TransformerTestCase


class TestChainSplitter(TransformerTestCase):
    TRANSFORMER_TYPE = ClassRemover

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
