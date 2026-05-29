import astroid
from dille.ast_transformation.transform import MLCodeTransformer
from dille.ast_transformation.steps.import_expander import ImportExpander


def test_import_alias_expansion():
    code = """
import numpy as np
a = np.array([1, 2])
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ImportExpander()]
    module = transformer._transform_module(module)
    transformed = module.as_string().strip()

    expected = """
import numpy
a = numpy.array([1, 2])
"""
    assert transformed == expected.strip()


def test_import_from_alias_expansion():
    code = """
from sklearn.preprocessing import StandardScaler as Scaler
ss = Scaler()
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ImportExpander()]
    module = transformer._transform_module(module)
    transformed = module.as_string().strip()

    expected = """
import sklearn.preprocessing
ss = sklearn.preprocessing.StandardScaler()
"""
    assert transformed == expected.strip()


def test_multiple_imports_expansion():
    code = """
from os import path as ospath, environ
p = ospath.join("a", "b")
e = environ["HOME"]
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ImportExpander()]
    module = transformer._transform_module(module)
    transformed = module.as_string().strip()

    expected = """
import os
p = os.path.join('a', 'b')
e = os.environ['HOME']
"""
    assert transformed == expected.strip()


def test_nested_alias_expansion():
    code = """
import numpy as np
f(np.array([1, 2]), x[np.mean])
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ImportExpander()]
    module = transformer._transform_module(module)
    transformed = module.as_string().strip()

    expected = """
import numpy
f(numpy.array([1, 2]), x[numpy.mean])
"""
    assert transformed == expected.strip()


def test_identical_object_name_expansion():
    code = """
import numpy as np
from tqdm import tqdm
iterator = tqdm(np.array([1, 2]))
"""
    module = astroid.parse(code)
    transformer = MLCodeTransformer()
    transformer._transformers = [ImportExpander()]
    module = transformer._transform_module(module)
    transformed = module.as_string().strip()

    expected = """
import numpy
import tqdm
iterator = tqdm.tqdm(numpy.array([1, 2]))
"""
    assert transformed == expected.strip()
