"""
Tests how column assignments (e.g., `X[["x1"]] = ...`) are taken into account when resolving the properties of the frame
they assign to (#78, #157).

Every script loads a frame whose columns `x1` and `x2` have missing values and `x3` has none, assigns one or more of
its columns, and calls `LogisticRegression.fit`. A test-only rule records the `X` argument of that call, as it appears at
the call (`EnrichedKwargs.get_node`), and the tests request its properties. A column that is assigned after the latest
assignment of the complete frame is resolved through the value assigned to it; the other columns are resolved through
the frame.
"""

from textwrap import dedent

import astroid
import astroid.nodes as nodes
import pandas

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
# Lies outside the range of the data, so that filling missing values with it changes the statistics of a column.
_FILL_VALUE = 100

_FIT_ARGUMENTS: dict[str, nodes.NodeNG] = dict()


@rule(rule_id=_OBSERVER_RULE_ID, api_endpoint=_FIT_ENDPOINT, tags=["test"])
def observe_fit_argument(context: RuleEvaluationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    _FIT_ARGUMENTS["used"] = kwargs.get_node(keyword="X")
    _FIT_ARGUMENTS["resolved"] = kwargs.get(keyword="X")
    # This rule only records the argument; the tests make the assertions.
    return True


def _script(body: str, *, fitted_name: str) -> str:
    """Builds a script that loads the frame as `X`, runs `body`, and fits a model on `fitted_name`."""
    header = dedent(f"""
        import pandas
        import sklearn.impute
        import sklearn.linear_model
        import sklearn.model_selection
        import sklearn.preprocessing
        data = pandas.read_csv(r"{get_dataset_path(_DATASET_KEY)}")
        labels = pandas.read_csv(r"{get_dataset_path(_LABELS_KEY)}")
        y = labels["y"]
        imputer = sklearn.impute.SimpleImputer(strategy="mean")
        fill_value = {_FILL_VALUE}
        """)
    footer = dedent(f"""
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit({fitted_name}, y)
        """)
    source = header + _FRAME_ASSIGNMENT + "\n" + dedent(body) + footer
    return source


def _imputation_body() -> str:
    """Imputes `x1` with an estimator, which returns an array."""
    body = "\n".join(['selected = X[["x1"]]', _COLUMN_ASSIGNMENT]) + "\n"
    return body


def _fill_body(*, frame: str) -> str:
    """Fills the missing values of `x1` (as the preprocessing splits `X["x1"] = X["x1"].fillna(v)`)."""
    body = f'selected = {frame}["x1"]\n{frame}["x1"] = selected.fillna(fill_value)\n'
    return body


def _load_data() -> pandas.DataFrame:
    data = pandas.read_csv(get_dataset_path(_DATASET_KEY))[["x1", "x2", "x3"]]
    return data


def test_dataset_has_missing_values_in_the_imputed_column():
    """Sanity check of the precondition all other tests rely on: before imputation, `x1` has missing values."""
    data = _load_data()

    assert data["x1"].isna().any()
    assert data["x2"].isna().any()
    assert not data["x3"].isna().any()


class _ColumnAssignmentTestCase(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_OBSERVER_RULE_ID]
    TEST_RULES = [observe_fit_argument]

    def _get_property(self, property_name: str, column_name: str, *, argument_key: str = "used") -> object:
        prop = self.checker.state.property_resolver.get_property(
            node=_FIT_ARGUMENTS[argument_key], property=property_name, column_name=column_name
        )
        return prop

    def _assert_hasna(self, expected: dict[str, bool], *, case: str) -> None:
        for column, expected_hasna in expected.items():
            hasna = self._get_property("hasna", column)
            assert hasna is expected_hasna, f"{case}: {column}"


class TestColumnAssignmentResolution(_ColumnAssignmentTestCase):
    """A column that is assigned on its own is resolved through its value; the other columns through the frame."""

    def test_resolves_assigned_columns_through_their_values(self):
        cases = [
            ("imputation", _imputation_body(), dict(x1=False, x2=True, x3=False)),
            ("fill", _fill_body(frame="X"), dict(x1=False, x2=True, x3=False)),
            (
                "imputation of two columns",
                'selected = X[["x1", "x2"]]\nX[["x1", "x2"]] = imputer.fit_transform(selected)\n',
                dict(x1=False, x2=False, x3=False),
            ),
            (
                "imputations of one column each",
                'selected = X["x1"]\nX["x1"] = selected.fillna(fill_value)\n'
                'other = X["x2"]\nX["x2"] = other.fillna(fill_value)\n',
                dict(x1=False, x2=False, x3=False),
            ),
        ]
        for case, body, expected in cases:
            self.walk_script(_script(body, fitted_name="X"))
            self._assert_hasna(expected, case=case)

    def test_resolves_other_properties_of_an_assigned_column(self):
        filled = _load_data()["x1"].fillna(_FILL_VALUE)
        self.walk_script(_script(_fill_body(frame="X"), fitted_name="X"))

        assert self._get_property("nunique", "x1") == filled.nunique()
        assert self._get_property("max", "x1") == filled.max()
        assert self._get_property("dtype", "x1") == str(filled.dtype)


class TestColumnAssignmentResolutionThroughAttributes(_ColumnAssignmentTestCase):
    """
    A column that is assigned as an attribute (e.g., `X.x1 = ...`) is resolved like one that is assigned as a subscript, as
    both share the column's trace: the latest assignment through either syntax counts (#187).
    """

    def test_resolves_columns_assigned_as_attributes_through_their_values(self):
        cases = [
            (
                "attribute",
                dedent("""
                    selected = X["x1"]
                    X.x1 = selected.fillna(fill_value)
                    """),
                dict(x1=False, x2=True, x3=False),
            ),
            (
                "attribute after subscript",
                dedent("""
                    selected = X["x1"]
                    X["x1"] = selected.fillna(fill_value)
                    X.x1 = selected
                    """),
                dict(x1=True, x2=True),
            ),
            (
                "subscript after attribute",
                dedent("""
                    selected = X["x1"]
                    X.x1 = selected
                    X["x1"] = selected.fillna(fill_value)
                    """),
                dict(x1=False, x2=True),
            ),
        ]
        for case, body, expected in cases:
            self.walk_script(_script(body, fitted_name="X"))
            self._assert_hasna(expected, case=case)


class TestColumnAdditionResolution(_ColumnAssignmentTestCase):
    """
    A column that is added to a frame by assignment (e.g., `X["new"] = ...`) is part of the frame's structure: pandas
    appends it to `columns`, and `column_count` and `shape` count it (#169). Assigning a column that the frame has doesn't
    change its structure.
    """

    def test_adds_assigned_columns_to_the_structure(self):
        cases = [
            ("one column", 'X["new"] = X["x1"]\n', ["x1", "x2", "x3", "new"]),
            ("two columns at once", 'X[["d", "e"]] = X[["x1", "x2"]]\n', ["x1", "x2", "x3", "d", "e"]),
            ("a column that the frame has", 'X["x1"] = X["x3"]\n', ["x1", "x2", "x3"]),
            (
                "a new column, assigned again as an attribute",
                dedent("""
                    X["new"] = X["x1"]
                    X.new = X["x2"]
                    """),
                ["x1", "x2", "x3", "new"],
            ),
            (
                "new columns in the order of their first assignment",
                dedent("""
                    X["d"] = X["x1"]
                    X["e"] = X["x2"]
                    X["d"] = X["x3"]
                    """),
                ["x1", "x2", "x3", "d", "e"],
            ),
        ]
        for case, body, expected_columns in cases:
            self.walk_script(_script(body, fitted_name="X"))
            self._assert_structure(expected_columns, case=case)

    def test_leaves_out_columns_added_after_the_use_or_before_a_complete_assignment(self):
        cases = [
            (
                "added after the use",
                dedent("""
                    X_before = X.copy()
                    X["new"] = X["x1"]
                    """),
                "X_before",
            ),
            ("added before a complete assignment", 'X["new"] = X["x1"]\n' + _FRAME_ASSIGNMENT + "\n", "X"),
        ]
        for case, body, fitted_name in cases:
            self.walk_script(_script(body, fitted_name=fitted_name))
            self._assert_structure(["x1", "x2", "x3"], case=case)

    def _assert_structure(self, expected_columns: list[str], *, case: str) -> None:
        row_count = len(_load_data())

        columns = self._get_property("columns", None)
        column_count = self._get_property("column_count", None)
        shape = self._get_property("shape", None)

        assert list(columns) == expected_columns, case
        assert column_count == len(expected_columns), case
        assert tuple(shape) == (row_count, len(expected_columns)), case


class TestColumnAdditionResolutionThroughOperationsAndAliases(_ColumnAssignmentTestCase):
    """
    An operation on the complete frame (e.g., `X.drop(...)`) and an alias (e.g., `Z = X`) keep the columns that are added
    before them, and a column can be added to their result as well (#169).
    """

    def test_keeps_added_columns_through_operations(self):
        cases = [
            (
                "drop",
                dedent("""
                    X["new"] = X["x1"]
                    dropped = ["x3"]
                    features = X.drop(columns=dropped)
                    """),
                "features",
                ["x1", "x2", "new"],
            ),
            (
                "train_test_split",
                dedent("""
                    X["new"] = X["x1"]
                    split_size = 0.2
                    seed = 0
                    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
                        X, y, test_size=split_size, random_state=seed
                    )
                    """),
                "X_train",
                ["x1", "x2", "x3", "new"],
            ),
            (
                "added after a drop",
                dedent("""
                    dropped = ["x3"]
                    features = X.drop(columns=dropped)
                    features["new"] = features["x1"]
                    """),
                "features",
                ["x1", "x2", "new"],
            ),
        ]
        for case, body, fitted_name, expected_columns in cases:
            self.walk_script(_script(body, fitted_name=fitted_name))
            columns = self._get_property("columns", None)
            assert list(columns) == expected_columns, case

    def test_keeps_added_columns_through_aliases(self):
        cases = [
            (
                "added before the alias",
                dedent("""
                    X["new"] = X["x1"]
                    Z = X
                    """),
            ),
            (
                "added through the alias",
                dedent("""
                    Z = X
                    Z["new"] = Z["x1"]
                    """),
            ),
        ]
        for case, body in cases:
            self.walk_script(_script(body, fitted_name="Z"))
            columns = self._get_property("columns", None)
            assert list(columns) == ["x1", "x2", "x3", "new"], case


class TestColumnAssignmentResolutionOrder(_ColumnAssignmentTestCase):
    """Only the assignments before the use count, and assigning the complete frame replaces earlier column assignments."""

    def test_resolves_a_column_through_a_complete_assignment_after_it(self):
        body = _fill_body(frame="X") + _FRAME_ASSIGNMENT + "\n"
        self.walk_script(_script(body, fitted_name="X"))

        self._assert_hasna(dict(x1=True, x2=True), case="frame assigned after the column")

    def test_resolves_a_column_used_before_its_assignment_through_the_frame(self):
        body = "X_before = X.copy()\n" + _fill_body(frame="X")
        self.walk_script(_script(body, fitted_name="X_before"))

        self._assert_hasna(dict(x1=True, x2=True), case="copied before the column assignment")


class TestColumnAssignmentResolutionByPosition(_ColumnAssignmentTestCase):
    """
    pandas assigns columns by position (`X[["a", "b"]] = other` assigns the first column of `other` to `a`), so an assigned
    column is resolved as the column at the same position in the assigned value, whatever its label.
    """

    def test_resolves_a_column_as_the_column_at_its_position_in_the_assigned_value(self):
        data = _load_data()
        cases = [
            ('X["x1"] = X["x3"]\n', dict(x1="x3", x2="x2")),
            ('X[["x1", "x2"]] = X[["x3", "x1"]]\n', dict(x1="x3", x2="x1")),
        ]
        for body, sources in cases:
            self.walk_script(_script(body, fitted_name="X"))
            for column, source in sources.items():
                assert self._get_property("hasna", column) is bool(data[source].isna().any()), (body, column)
                assert self._get_property("nunique", column) == data[source].nunique(), (body, column)


class TestColumnAssignmentResolutionThroughAliases(_ColumnAssignmentTestCase):
    """
    An alias (e.g., `Z = X`) holds the columns that are assigned before it, as well as those assigned through the alias
    itself. Assigning a column through one name and using it through another is not supported (#130).
    """

    def test_resolves_a_column_assigned_before_an_alias(self):
        cases = [
            ("alias", "Z = X\n"),
            ("tuple alias", "Z, labels_alias = X, y\n"),
            ("alias of an alias", "W = X\nZ = W\n"),
        ]
        for case, alias in cases:
            self.walk_script(_script(_fill_body(frame="X") + alias, fitted_name="Z"))
            self._assert_hasna(dict(x1=False, x2=True), case=case)

    def test_resolves_a_column_assigned_through_an_alias(self):
        body = "Z = X\n" + _fill_body(frame="Z")
        self.walk_script(_script(body, fitted_name="Z"))

        self._assert_hasna(dict(x1=False, x2=True), case="assigned through the alias")


class TestColumnAssignmentResolutionThroughSubscripts(_ColumnAssignmentTestCase):
    """A selection of columns (e.g., `X[["x1", "x2"]]`) holds the columns as they are assigned before the selection."""

    def test_resolves_a_column_selected_after_its_assignment(self):
        body = _imputation_body() + 'features = X[["x1", "x2", "x3"]]\n'
        self.walk_script(_script(body, fitted_name="features"))

        self._assert_hasna(dict(x1=False, x2=True, x3=False), case="selected after the column assignment")

    def test_resolves_a_column_selected_before_its_assignment(self):
        self.walk_script(_script(_imputation_body(), fitted_name="selected"))

        self._assert_hasna(dict(x1=True), case="selected before the column assignment")


class TestColumnAssignmentResolutionThroughOperations(_ColumnAssignmentTestCase):
    """
    An operation on the complete frame (e.g., `X.drop(...)`) keeps the columns as they are assigned before it, as its
    guarantees resolve the properties of their inputs where the operation uses them.
    """

    def test_resolves_a_column_through_an_operation_after_its_assignment(self):
        cases = [
            ("drop", 'dropped = ["x3"]\nfeatures = X.drop(columns=dropped)\n', "features"),
            (
                "train_test_split",
                "split_size = 0.2\nseed = 0\n"
                "X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split("
                "X, y, test_size=split_size, random_state=seed)\n",
                "X_train",
            ),
            (
                "StandardScaler",
                "scaler = sklearn.preprocessing.StandardScaler()\nfeatures = scaler.fit_transform(X)\n",
                "features",
            ),
        ]
        for case, operation, fitted_name in cases:
            self.walk_script(_script(_fill_body(frame="X") + operation, fitted_name=fitted_name))
            self._assert_hasna(dict(x1=False, x2=True), case=case)

    def test_resolves_other_properties_through_an_operation_after_the_assignment(self):
        filled = _load_data()["x1"].fillna(_FILL_VALUE)
        body = _fill_body(frame="X") + 'dropped = ["x3"]\nfeatures = X.drop(columns=dropped)\n'
        self.walk_script(_script(body, fitted_name="features"))

        assert self._get_property("nunique", "x1") == filled.nunique()
        assert self._get_property("max", "x1") == filled.max()


class TestColumnAssignmentResolutionOfArguments(_ColumnAssignmentTestCase):
    """The properties of a call's argument are those of the argument at the call."""

    def test_argument_resolution_substitutes_the_frame_assignment_for_the_used_argument(self):
        """
        `get_node` returns the argument at the `fit` call, whereas `get` returns the `AssignName` of the frame's latest
        complete assignment, which identifies the frame but precedes the column assignment.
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
