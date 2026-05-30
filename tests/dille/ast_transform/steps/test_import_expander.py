import astroid
from dille.ast_transformation.transform import MLCodeTransformer
from dille.ast_transformation.steps.import_expander import ImportExpander
from tests.util.transformer_test_case import TransformerTestCase


class TestImportExpander(TransformerTestCase):
    TRANSFORMER_TYPE = ImportExpander

    def test_import_alias_expansion(self):
        code = """
import numpy as np
a = np.array([1, 2])
    """
        transformed = self._transform(code)
        expected = """
import numpy
a = numpy.array([1, 2])
"""
        assert transformed.strip() == expected.strip()

    def test_import_from_alias_expansion(self):
        code = """
from sklearn.preprocessing import StandardScaler as Scaler
ss = Scaler()
"""
        transformed = self._transform(code)

        expected = """
import sklearn.preprocessing
ss = sklearn.preprocessing.StandardScaler()
"""
        assert transformed.strip() == expected.strip()

    def test_multiple_imports_expansion(self):
        code = """
from os import path as ospath, environ
p = ospath.join("a", "b")
e = environ["HOME"]
"""
        transformed = self._transform(code)
        expected = """
import os
p = os.path.join('a', 'b')
e = os.environ['HOME']
"""
        assert transformed.strip() == expected.strip()

    def test_nested_alias_expansion(self):
        code = """
import numpy as np
f(np.array([1, 2]), x[np.mean])
"""
        transformed = self._transform(code)
        expected = """
import numpy
f(numpy.array([1, 2]), x[numpy.mean])
"""
        assert transformed.strip() == expected.strip()

    def test_identical_object_name_expansion(self):
        code = """
import numpy as np
from tqdm import tqdm
iterator = tqdm(np.array([1, 2]))
"""
        transformed = self._transform(code)

        expected = """
import numpy
import tqdm
iterator = tqdm.tqdm(numpy.array([1, 2]))
"""
        assert transformed.strip() == expected.strip()
