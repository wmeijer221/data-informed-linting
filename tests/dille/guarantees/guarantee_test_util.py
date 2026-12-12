"""
Harness for guarantee tests in the style of `test_expanded_guarantees.py`: a script ends in `LogisticRegression.fit`,
a test-only rule records the arguments of that call, and tests resolve the properties of those arguments to compare
them with the values that the real libraries calculate.
"""

from collections.abc import Callable
from textwrap import dedent
from typing import Any, Optional

import astroid.nodes as nodes
import pandas
import pytest

from dille.guarantees.calculator import GuaranteeCalculatorError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from tests.resources.resource_management import get_dataset_path
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

_FIT_ENDPOINT = "sklearn.linear_model.LogisticRegression.fit"
_OBSERVE_RULE_ID = "TEST-GUARANTEE-FIT-ARGUMENTS"
_IMPORTS = (
    "imblearn",
    "imblearn.combine",
    "imblearn.over_sampling",
    "imblearn.under_sampling",
    "numpy",
    "pandas",
    "sklearn.cluster",
    "sklearn.decomposition",
    "sklearn.feature_extraction",
    "sklearn.feature_extraction.text",
    "sklearn.feature_selection",
    "sklearn.impute",
    "sklearn.linear_model",
    "sklearn.manifold",
    "sklearn.preprocessing",
    "sklearn.utils",
)

FIT_ARGUMENTS: dict[str, nodes.NodeNG] = dict()


@rule(rule_id=_OBSERVE_RULE_ID, api_endpoint=_FIT_ENDPOINT, tags=["test"])
def observe_fit_arguments(context: RuleEvaluationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    # Records the arguments as they appear at the call, of which rules request properties.
    FIT_ARGUMENTS["X"] = kwargs.get_node(keyword="X")
    FIT_ARGUMENTS["y"] = kwargs.get_node(keyword="y")
    # This rule only records the arguments; the tests make the assertions.
    return True


def script(body: str, *, extra_imports: tuple[str, ...] = tuple(), **datasets: str) -> str:
    """Prefixes the body with imports and with `pandas.read_csv` calls for each `name=dataset_key`."""
    imports = "".join(f"import {module}\n" for module in (*_IMPORTS, *extra_imports))
    loads = "".join(f'{name} = pandas.read_csv(r"{get_dataset_path(key)}")\n' for name, key in datasets.items())
    footer = dedent("""
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit(X, y)
        """)
    source = imports + loads + dedent(body) + footer
    return source


def load(dataset_key: str) -> pandas.DataFrame:
    data = pandas.read_csv(get_dataset_path(dataset_key))
    return data


def assert_caused_by[TError: BaseException](resolve: Callable[[], Any], error_type: type[TError]) -> TError:
    """
    Asserts that resolving a property raises a `GuaranteeCalculatorError` caused by `error_type`, which may be wrapped
    by further errors (e.g., by `GuaranteeCalculationError` when a regular calculator raises it).
    """
    with pytest.raises(GuaranteeCalculatorError) as raised:
        resolve()
    causes = list()
    cause = raised.value.__cause__
    while cause is not None:
        causes.append(cause)
        cause = cause.__cause__
    matches = [cause for cause in causes if isinstance(cause, error_type)]
    assert len(matches) > 0, f"Expected a {error_type.__name__} among the causes, received {causes!r}"
    return matches[0]


def assert_not_derivable(resolve: Callable[[], Any], *, guarantee_prefix: str) -> GuaranteeNotDerivableError:
    """Asserts that a property is not derivable, according to the guarantee whose ID starts with `guarantee_prefix`."""
    cause = assert_caused_by(resolve, GuaranteeNotDerivableError)
    assert cause.guarantee_id.startswith(guarantee_prefix), cause.guarantee_id
    return cause


def spearman_dict(data: pandas.DataFrame, column: Any) -> dict[Any, float]:
    """Calculates the `spearman` property of a column: its correlation with every column of the frame."""
    correlation = {other: data[column].corr(data[other], method="spearman") for other in data.columns}
    return correlation


def assert_correlations_equal(actual: dict[Any, float], expected: dict[Any, float]) -> None:
    assert set(actual) == set(expected)
    for column, value in expected.items():
        assert actual[column] == pytest.approx(value, nan_ok=True), column


class FitArgumentTestCase(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_OBSERVE_RULE_ID]
    TEST_RULES = [observe_fit_arguments]

    def fit_property(self, parameter: str, property_name: str, column_name: Optional[str] = None) -> Any:
        prop = self.checker.state.property_resolver.get_property(
            node=FIT_ARGUMENTS[parameter], property=property_name, column_name=column_name
        )
        return prop

    def walk_body(self, body: str, *, extra_imports: tuple[str, ...] = tuple(), **datasets: str) -> None:
        source = script(body, extra_imports=extra_imports, **datasets)
        self.walk_script(source)
