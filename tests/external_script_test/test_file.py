"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils
# import astroid

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker


IMBALANCE_RULE_ID = "dille-skrff004-target-classes-must-be-balanced"


class TestSklearnRandomForest(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_evaluate_external_script(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        # with open("file.py", "r") as file:
        #     script = file.read()

        # module = astroid.parse(script)
        # self.walk(module)

        # received_messages = self.checker.linter.release_messages()
        # print(received_messages)
