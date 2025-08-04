from pylint.testutils import CheckerTestCase
from pylint.testutils.unittest_linter import UnittestLinter


class CheckerTestCaseWithArgs(CheckerTestCase):
    """
    Extention to `pylint.testutils.CheckerTestCase` that allows you
    to pass additional args and kwargs to the checker class constructor.
    """

    CHECKER_ARGS = tuple()
    CHECKER_KWARGS = dict()

    def setup_method(self):
        # This is mostly copied from `pylint.testutils.CheckerTestCase.setup_method`
        self.linter = UnittestLinter()
        self.checker = self.CHECKER_CLASS(self.linter, *self.CHECKER_ARGS, **self.CHECKER_KWARGS)
        for key, value in self.CONFIG.items():
            setattr(self.checker.linter.config, key, value)
        self.checker.open()
