"""
Demonstrates how column assignments (e.g., `X[["x1"]] = ...`) are, and are not, taken into account when resolving
the properties of the frame they assign to.

Every script loads a frame whose column `x1` has missing values, imputes only `x1`, and assigns it back into the frame
before calling `LogisticRegression.fit`. After imputation, `x1` has no missing values; `x2` keeps its missing values,
and `x3` never had any. A test-only rule records the arguments of the `fit` call in two ways:

- `used`: the `X` argument as it appears at the `fit` call (`EnrichedKwargs.get_node`), and
- `resolved`: the `X` argument as rules and guarantees receive it (`EnrichedKwargs.get`), which substitutes the
  `AssignName` of the latest assignment to the complete frame for the argument.

Two gaps cause stale properties for the imputed column (#78):

- Gap 1: the property resolver does not resolve a column through the value assigned to it. This has two parts:
  - Gap 1a: `PropertyResolver._resolve_property_for_name` only considers the trace of the complete frame, so a
    column-specific request on the frame's name never considers the column's trace.
  - Gap 1b: a subscript read (e.g., `X[["x1", "x2"]]`) does find the column assignment in the column's trace, but
    then resolves the assignment target (`X[["x1"]]` in a store context) as if it were another read of the frame.
    That read precedes the column assignment, so it resolves through the frame's latest complete assignment.
- Gap 2: `EnrichedKwargs.get` replaces the argument with the frame's latest complete assignment, which precedes
  the column assignment. Hence, even a resolver that considers column traces cannot know that the column was
  assigned before the argument was used. This affects rules and guarantees alike, because guarantees resolve
  their inputs with the same method (e.g., `inherit_property`).

The test of gap 1a requests properties of the `used` argument, so it only depends on gap 1a. The test of gap 1b
requests a property of a name assigned from a subscript read; its own assignment is the latest, so it only depends
on gap 1b. The tests of gap 2 request properties the way rules and guarantees do, so they depend on gap 1a as well.
"""

from textwrap import dedent

import astroid
import astroid.nodes as nodes
import pandas
import pytest

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from tests.resources.resource_management import get_dataset_path
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

_OBSERVER_RULE_ID = "TEST-COLUMN-ASSIGNMENT-OBSERVE"
_FIT_ENDPOINT = "sklearn.linear_model.LogisticRegression.fit"
_DATASET_KEY = "mixed_dataset_with_missing_values"
_LABELS_KEY = "binary_labels"

_FRAME_ASSIGNMENT = 'X = data[["x1", "x2", "x3"]]'
_COLUMN_ASSIGNMENT = 'X[["x1"]] = imputer.fit_transform(selected)'

_GAP_1A_REASON = (
    "Gap 1a: a column-specific request on a frame's name resolves through the frame's latest complete assignment, "
    "and never considers the column's trace (#78)."
)
_GAP_1B_REASON = (
    "Gap 1b: a subscript read finds the column assignment, but resolves its target as another read of the frame "
    "instead of through the assigned value (#78)."
)
_GAP_2_REASON = (
    "Gap 2: `EnrichedKwargs.get` substitutes the frame's latest complete assignment for the argument, which precedes "
    "the column assignment (and gap 1 applies as well) (#78)."
)

_FIT_ARGUMENTS: dict[str, nodes.NodeNG] = dict()


@rule(rule_id=_OBSERVER_RULE_ID, api_endpoint=_FIT_ENDPOINT, tags=["test"])
def observe_fit_argument(context: RuleEvaluationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    _FIT_ARGUMENTS["used"] = kwargs.get_node(keyword="X")
    _FIT_ARGUMENTS["resolved"] = kwargs.get(keyword="X")
    # This rule only records the argument; the tests make the assertions.
    return True


def _script(body: str, *, fitted_name: str) -> str:
    """Builds a script that loads the frame, runs `body`, and fits a model on `fitted_name`."""
    header = dedent(f"""
        import pandas
        import sklearn.impute
        import sklearn.linear_model
        import sklearn.preprocessing
        data = pandas.read_csv(r"{get_dataset_path(_DATASET_KEY)}")
        labels = pandas.read_csv(r"{get_dataset_path(_LABELS_KEY)}")
        y = labels["y"]
        imputer = sklearn.impute.SimpleImputer(strategy="mean")
        """)
    footer = dedent(f"""
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit({fitted_name}, y)
        """)
    source = header + dedent(body) + footer
    return source


def _imputation_body() -> str:
    body = "\n".join([_FRAME_ASSIGNMENT, 'selected = X[["x1"]]', _COLUMN_ASSIGNMENT]) + "\n"
    return body


def test_dataset_has_missing_values_in_the_imputed_column():
    """Sanity check of the precondition all other tests rely on: before imputation, `x1` has missing values."""
    data = pandas.read_csv(get_dataset_path(_DATASET_KEY))

    assert data["x1"].isna().any()
    assert data["x2"].isna().any()
    assert not data["x3"].isna().any()


class TestColumnAssignmentResolution(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_OBSERVER_RULE_ID]
    TEST_RULES = [observe_fit_argument]

    # --- Behavior that works, for contrast. ---

    def test_resolves_columns_that_were_not_assigned_through_the_frame_name(self):
        self.walk_script(_script(_imputation_body(), fitted_name="X"))

        assert self._get_property("used", "hasna", "x2") is True
        assert self._get_property("used", "hasna", "x3") is False

    def test_argument_resolution_substitutes_the_frame_assignment_for_the_used_argument(self):
        """
        Pins the mechanism behind gap 2: `get_node` returns the argument at the `fit` call, whereas `get` returns the
        `AssignName` of the frame's latest complete assignment, which precedes the column assignment.
        """
        self.walk_script(_script(_imputation_body(), fitted_name="X"))

        used = _FIT_ARGUMENTS["used"]
        resolved = _FIT_ARGUMENTS["resolved"]
        column_assignment = self._find_statement(used, _COLUMN_ASSIGNMENT)
        frame_assignment = self._find_statement(used, _FRAME_ASSIGNMENT)
        assert isinstance(used, nodes.Name)
        assert used.lineno > column_assignment.lineno
        assert isinstance(resolved, nodes.AssignName)
        assert resolved.lineno == frame_assignment.lineno
        assert resolved.lineno < column_assignment.lineno

    # --- Gap 1 ---

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=_GAP_1A_REASON)
    def test_resolves_imputed_column_through_the_frame_name_used_after_the_assignment(self):
        self.walk_script(_script(_imputation_body(), fitted_name="X"))

        hasna = self._get_property("used", "hasna", "x1")

        assert hasna is False

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=_GAP_1B_REASON)
    def test_resolves_imputed_column_through_a_subscript_read_after_the_assignment(self):
        body = _imputation_body() + 'features = X[["x1", "x2", "x3"]]\n'
        self.walk_script(_script(body, fitted_name="features"))

        hasna = self._get_property("resolved", "hasna", "x1")

        assert hasna is False

    # --- Gap 2 ---

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=_GAP_2_REASON)
    def test_resolves_imputed_column_through_the_argument_as_rules_receive_it(self):
        self.walk_script(_script(_imputation_body(), fitted_name="X"))

        hasna = self._get_property("resolved", "hasna", "x1")

        assert hasna is False

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=_GAP_2_REASON)
    def test_resolves_imputed_column_through_a_guarantee_that_inherits_from_the_frame(self):
        """
        Even when the property of the `fit` argument is requested at the `fit` call, the `StandardScaler` guarantee
        resolves its own input through `EnrichedKwargs.get` (in `inherit_property`), which loses the column assignment.
        """
        body = _imputation_body() + "scaler = sklearn.preprocessing.StandardScaler()\nscaled = scaler.fit_transform(X)\n"
        self.walk_script(_script(body, fitted_name="scaled"))

        hasna = self._get_property("used", "hasna", "x1")

        assert hasna is False

    def _get_property(self, argument_key: str, property_name: str, column_name: str) -> object:
        prop = self.checker.state.property_resolver.get_property(
            node=_FIT_ARGUMENTS[argument_key], property=property_name, column_name=column_name
        )
        return prop

    def _find_statement(self, node: nodes.NodeNG, source: str) -> nodes.Assign:
        # Normalizes the source the way astroid renders it (e.g., quotes).
        normalized_source = astroid.parse(source).body[0].as_string()
        statements = [
            statement
            for statement in node.root().body
            if isinstance(statement, nodes.Assign) and statement.as_string() == normalized_source
        ]
        assert len(statements) == 1, f"Expected exactly one statement `{source}`, found {len(statements)}"
        statement = statements[0]
        return statement
