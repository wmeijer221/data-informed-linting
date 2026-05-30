from typing import Tuple, Optional

from dille.ast_transformation.steps.inplace_to_explicit_assignments import InplaceToExplicitAssignment

from tests.util.transformer_test_case import TransformerTestCase


class TestInplaceToExplicitAssignment(TransformerTestCase):
    """Tests for AST transformations, specifically the InplaceToExplicitAssignment."""
    TRANSFORMER_TYPE = InplaceToExplicitAssignment
    TRANSFORMER_KWARGS = dict()

    def test_simple_inplace(self):
        """Tests basic inplace transformation."""
        source = "df.drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "df = df.drop('a')" in transformed

    def test_subscript_inplace(self):
        """Tests inplace transformation with subscript targets."""
        source = "data['df'].drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "data['df'] = data['df'].drop('a')" in transformed

    def test_attribute_inplace(self):
        """Tests inplace transformation with attribute targets."""
        source = "obj.df.drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "obj.df = obj.df.drop('a')" in transformed

    def test_nested_attribute_inplace(self):
        """Tests inplace transformation with nested attribute targets."""
        source = "obj.inner.df.drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "obj.inner.df = obj.inner.df.drop('a')" in transformed

    def test_nested_subscript_inplace(self):
        """Tests inplace transformation with nested subscript targets."""
        source = "data['outer']['inner'].drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "data['outer']['inner'] = data['outer']['inner'].drop('a')" in transformed

    def test_mixed_nested_inplace(self):
        """Tests inplace transformation with mixed attribute and subscript targets."""
        source = "obj.data['df'].drop('a', inplace=True)"
        transformed = self._transform(source)
        assert "obj.data['df'] = obj.data['df'].drop('a')" in transformed

    def test_custom_keyword_inplace_ignored(self):
        """Tests inplace transformation with custom keywords."""
        source = "df.sort_values(by='a', inplace_flag=True)"
        # Default should NOT transform it
        transformed_default = self._transform(source)
        assert "inplace_flag=True" in transformed_default

    def test_custom_keyword_inplace_processed(self):
        # Configured should transform it
        source = "df.sort_values(by='a', inplace_flag=True)"
        self.TRANSFORMER_KWARGS = {'inplace_keys':("inplace_flag",)}
        transformed_custom = self._transform(source)
        assert "df = df.sort_values(by='a')" in transformed_custom

    def test_multiple_keywords(self):
        """Tests inplace transformation with other keywords preserved."""
        source = "df.drop('a', axis=1, inplace=True, errors='ignore')"
        transformed = self._transform(source)
        assert "df = df.drop('a', axis=1, errors='ignore')" in transformed

    def test_not_inplace(self):
        """Tests that calls without inplace=True are not transformed."""
        source = "df.drop('a', inplace=False)"
        transformed = self._transform(source)
        assert "df.drop('a', inplace=False)" in transformed
