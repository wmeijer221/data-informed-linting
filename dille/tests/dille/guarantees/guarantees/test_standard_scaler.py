import importlib
import pylint.testutils

import dille.config
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.data_tracer import DataTracer


from dille.tests.resources.resource_management import load_data_based_script_as_ast


class TestSklearnStandardScaler(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)
        importlib.reload(dille.config)
        dille.config.initialize()

    def test_adds_properties(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tree = load_data_based_script_as_ast(
            "simple_standard_scaler", ["numeric_uniform_dataset"])
        self.walk(tree)

        dc: DataTracer = self.checker._data_context
        props = dc.get_properties('scaled', tree.body[-1])
        mean = props.properties.get_from_terminal('mean')
        assert len(mean) == 1
        mean = mean[0]
        assert len(mean) == 3
        assert all(mn == 0 for mn in mean)
        std = props.properties.get_from_terminal('std')
        assert len(std) == 1
        std = std[0]
        assert len(std) == 3
        assert all(st == 1 for st in std)
