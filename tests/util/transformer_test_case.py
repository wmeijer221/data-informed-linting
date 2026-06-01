from typing import Type

import astroid

from dille.ast_transformation.transform import MLCodeTransformer
from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer


class TransformerTestCase:
    TRANSFORMER_TYPE: Type[AstroidTransformer]
    TRANSFORMER_KWARGS = dict()

    # def setup_method(self):
    #     """Helper to transform source code using ChainSplitter."""
    #     self._transformer = self.TRANSFORMER_TYPE(**self.TRANSFORMER_KWARGS)
    #     transformers = [self._transformer]
    #     self._ml_code_transformer = MLCodeTransformer(transformers=transformers)

    def _transform(self, source: str) -> str:
        self._transformer = self.TRANSFORMER_TYPE(**self.TRANSFORMER_KWARGS)
        transformers = [self._transformer]
        self._ml_code_transformer = MLCodeTransformer(transformers=transformers)

        tree = astroid.parse(source)
        transformed = tree.as_string()
        return transformed
