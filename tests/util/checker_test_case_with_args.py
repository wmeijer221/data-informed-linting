from dataclasses import replace
from typing import Any, Callable

import astroid
import astroid.nodes as nodes
from pylint.testutils import CheckerTestCase
from pylint.testutils.unittest_linter import UnittestLinter

import dille.exceptions.safe as safe
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee import Guarantee
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule import Rule
from dille.rules.rule_result import RuleResult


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
        "config": DatasetApiConflictCheckerConfig()
    }
    TARGET_RULES: list[str] = list()

    # TODO: Most subclasses overwrite this setting, so it should
    # probably be False by default.
    RUN_SAFE = True
    TEST_RULES: list[Rule | Callable[[RuleEvaluationContext], bool | RuleResult]] = list()
    TEST_GUARANTEES: list[Guarantee | Callable[[GuaranteeCalculationContext], Any]] = list()

    def setup_method(self) -> None:
        self._initialize_checker()

    def walk_script(self, source: str, refresh_checker: bool = True):
        """
        Parses the provided source file, transforms its AST and traverses that one
        for analysis, returns a copy of the untransformed AST for comparison in tes
        cases.
        """
        ast = astroid.parse(source, apply_transforms=False)
        transformed_ast = astroid.parse(source, apply_transforms=True)
        self.walk(transformed_ast, refresh_checker)
        return ast

    def walk(self, node: nodes.NodeNG, refresh_checker: bool = True):
        if refresh_checker:
            self._initialize_checker()
        res = super().walk(node)
        # Storing this for debugging, so you can see the code
        # when you set a break point elsewhere.
        self._source = node.as_string()
        return res

    def _initialize_checker(self) -> None:
        if hasattr(self, "checker"):
            self.checker.close()
        safe.set_global_run_safe(run_safe=self.RUN_SAFE)
        # This is mostly copied from `pylint.testutils.CheckerTestCase.setup_method`
        self.linter = UnittestLinter()
        checker_kwargs = self.CHECKER_KWARGS.copy()
        if self.TARGET_RULES:
            config = checker_kwargs.get("config") or DatasetApiConflictCheckerConfig()
            checker_kwargs["config"] = replace(config, rule_include_prefixes=self.TARGET_RULES)
        self.checker: DatasetApiConflictChecker = self.CHECKER_CLASS(self.linter, *self.CHECKER_ARGS, **checker_kwargs)
        if self.TEST_RULES:
            self.checker.state.rule_registry.inject(self.TEST_RULES)
        if self.TEST_GUARANTEES:
            self.checker.state.guarantee_registry.inject(self.TEST_GUARANTEES)
        if self.TEST_RULES or self.TEST_GUARANTEES:
            self.checker.refresh_registries()
        for key, value in self.CONFIG.items():
            setattr(self.checker.linter.config, key, value)
        self.checker.open()
