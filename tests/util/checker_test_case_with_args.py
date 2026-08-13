import astroid
import astroid.nodes as nodes
from pylint.testutils import CheckerTestCase
from pylint.testutils.unittest_linter import UnittestLinter

import dille.exceptions.safe as safe
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig


class DilleCheckerTestCase(CheckerTestCase):
    """
    Extention to `pylint.testutils.CheckerTestCase` that allows you
    to pass additional args and kwargs to the checker class constructor.
    """

    CHECKER_CLASS = DatasetApiConflictChecker

    CHECKER_ARGS = tuple()
    CHECKER_KWARGS = {
        # The default setting loads the depricated rules; if we don't do this,
        # a bunch of tests will fail... To-be removed when the depricated rules
        # are gone.
        "config": DatasetApiConflictCheckerConfig(load_depricated_guarantees=True, load_depricated_rules=True)
    }

    RUN_SAFE = True

    def setup_method(self):
        safe.set_global_run_safe(run_safe=self.RUN_SAFE)
        # This is mostly copied from `pylint.testutils.CheckerTestCase.setup_method`
        self.linter = UnittestLinter()
        self.checker: DatasetApiConflictChecker = self.CHECKER_CLASS(self.linter, *self.CHECKER_ARGS, **self.CHECKER_KWARGS)
        for key, value in self.CONFIG.items():
            setattr(self.checker.linter.config, key, value)
        self.checker.open()

    def walk(self, node: nodes.NodeNG):
        super().walk(node)
        # Storing this for debugging, so you can see the code
        # when you set a break point elsewhere.
        self._source = node.as_string()

    def walk_script(self, source: str):
        """
        Parses the provided source file, transforms its AST and traverses that one
        for analysis, returns a copy of the untransformed AST for comparison in tes
        cases.
        """
        ast = astroid.parse(source, apply_transforms=False)
        transformed_ast = astroid.parse(source, apply_transforms=True)
        self.walk(transformed_ast)
        return ast
