import pylint.testutils

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.astroid.call_name_resolver import CallNameResolver

from tests.resources.resource_management import load_data_based_script_as_ast


class TestSklearnLogisticRegression(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_resolve_from_import(self):
        tree = load_data_based_script_as_ast(script_key="simple_logit", dataset_keys=["spearman_correlated_data"])

        self.walk(tree)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        # TODO: This indexing is SUPER fragile, and should be replaced. Update it throughout the script
        name = resolver.resolve(tree.body[-1].value)
        assert name == "sklearn.metrics.accuracy_score"

        name = resolver.resolve(tree.body[-4].value)
        assert name == "sklearn.linear_model.LogisticRegression"

        name = resolver.resolve(tree.body[-5].value)
        assert name == "sklearn.model_selection.train_test_split"

        name = resolver.resolve(tree.body[-10].value)
        assert name == "pandas.read_csv"

    def test_resolve_from_name(self):
        tree = load_data_based_script_as_ast(script_key="simple_logit", dataset_keys=["spearman_correlated_data"])

        self.walk(tree)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        name = resolver.resolve(tree.body[-2].value)
        assert name == "sklearn.linear_model.LogisticRegression.predict"

        name = resolver.resolve(tree.body[-3].value)
        assert name == "sklearn.linear_model.LogisticRegression.fit"

    def test_resolve_from_return_type(self):
        tree = load_data_based_script_as_ast(
            script_key="simple_dataframe_dropna", dataset_keys=["numeric_uniform_dataset"]
        )

        self.walk(tree)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        name = resolver.resolve(tree.body[2].value)
        assert name == "pandas.read_csv"

        name = resolver.resolve(tree.body[4].value)
        assert name == "pandas.DataFrame.dropna"

        name = resolver.resolve(tree.body[5].value)
        assert name == "pandas.DataFrame.describe"

    def test_resolve_from_subscript_return_type(self):
        tree = load_data_based_script_as_ast(
            script_key="simple_series_dropna", dataset_keys=["numeric_uniform_dataset", "binary_labels"]
        )

        self.walk(tree)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        name = resolver.resolve(tree.body[2].value)
        assert name == "pandas.read_csv"

        # TODO: This is technically incorrect, and really should be `pandas.Series.dropna`;
        # ditto for the next assertion. See the note in `type_inference.py` for details.
        name = resolver.resolve(tree.body[8].value)
        assert name == "pandas.DataFrame.dropna"

        # TODO: This is not correct either as the iloc should not be there.
        name = resolver.resolve(tree.body[-1].value)
        assert name == "pandas.DataFrame.iloc.describe"

        name = resolver.resolve(tree.body[-2].value)
        assert name == "pandas.DataFrame.describe"
