import astroid
import pytest
from dille.ast_transformation.transform import MLCodeTransformer
from dille.ast_transformation.steps.class_remover import ClassRemover

def test_class_remover():
    code = """
class MyClass:
    def __init__(self):
        pass

def my_func():
    return 1

x = 10
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ClassRemover()]
    module = transformer._transform_module(module)
    
    # astroid as_string() output might differ in spacing
    expected = """
def my_func():
    return 1
x = 10
"""
    assert module.as_string().strip() == expected.strip()
