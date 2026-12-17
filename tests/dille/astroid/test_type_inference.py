from textwrap import dedent
from unittest.mock import patch

import astroid

from dille.astroid_tools.call_name_resolver import CallNameResolver
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import get_dataset_path, load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES


class TestSklearnLogisticRegression(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    RUN_SAFE = False

    def test_resolve_from_import(self):
        ast = load_data_based_script_as_ast("simple_logit", ["spearman_correlated_data"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        state = self.checker._state

        resolver = CallNameResolver(state=state)

        acc_score_call_assign = find_node(ast.body, is_included_filter=string_match("accuracy_score"))
        acc_score_name = resolver.resolve(acc_score_call_assign.value)
        assert acc_score_name == "sklearn.metrics.accuracy_score"

        lr_constr_assign = find_node(ast.body, is_included_filter=string_match("LogisticRegression"))
        lr_constr_name = resolver.resolve(lr_constr_assign.value)
        assert lr_constr_name == "sklearn.linear_model.LogisticRegression"

        split_call_assign = find_node(ast.body, is_included_filter=string_match("train_test_split"))
        split_name = resolver.resolve(split_call_assign.value)
        assert split_name == "sklearn.model_selection.train_test_split"

        read_csv_call_assign = find_node(ast.body, is_included_filter=string_match("pandas.read_csv"))
        read_csv_call_assign = resolver.resolve(read_csv_call_assign.value)
        assert read_csv_call_assign == "pandas.read_csv"

    def test_resolve_from_name(self):
        ast = load_data_based_script_as_ast("simple_logit", ["spearman_correlated_data"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        state = self.checker._state

        resolver = CallNameResolver(state=state)

        lr_predict_call_assign = find_node(ast.body, is_included_filter=string_match("model.predict"))
        lr_predict_name = resolver.resolve(lr_predict_call_assign.value)
        assert lr_predict_name == "sklearn.linear_model.LogisticRegression.predict"

        lr_fit_call_expr = find_node(ast.body, is_included_filter=string_match("model.fit"))
        split_name = resolver.resolve(lr_fit_call_expr.value)
        assert split_name == "sklearn.linear_model.LogisticRegression.fit"

    def test_resolve_from_return_type(self):
        ast = load_data_based_script_as_ast("simple_dataframe_dropna", ["numeric_uniform_dataset"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        state = self.checker._state

        read_cvs_call_assign = find_node(ast.body, is_included_filter=string_match("read_csv"))
        read_csv_name = state.call_name_resolver.resolve(read_cvs_call_assign.value)
        assert read_csv_name == "pandas.read_csv"

        dropna_call_assign = find_node(ast.body, is_included_filter=string_match("df.dropna"))
        dropna_name = state.call_name_resolver.resolve(dropna_call_assign.value)
        assert dropna_name == "pandas.DataFrame.dropna"

        describe_call_expr = find_node(ast.body, is_included_filter=string_match("df.describe"))
        describe_name = state.call_name_resolver.resolve(describe_call_expr.value)
        assert describe_name == "pandas.DataFrame.describe"

    def test_resolve_from_subscript_return_type(self):
        ast = load_data_based_script_as_ast("simple_series_dropna", ["numeric_uniform_dataset", "binary_labels"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        state = self.checker._state

        read_csv_call_assign = find_node(ast.body, is_included_filter=string_match("read_csv"))
        read_csv_name = state.call_name_resolver.resolve(read_csv_call_assign.value)
        assert read_csv_name == "pandas.read_csv"

        # TODO: This is technically incorrect, and really should be `pandas.Series.dropna`; ditto for the next assertion
        # (#102).
        dropna_call_assign = find_node(ast.body, is_included_filter=string_match("X.dropna"))
        dropna_name = state.call_name_resolver.resolve(dropna_call_assign.value)
        assert dropna_name == "pandas.DataFrame.dropna"

        # TODO: This is not correct either as the iloc should not be there (#102).
        y_describe_call_expr = find_node(ast.body, is_included_filter=string_match("y.describe"))
        y_describe_name = state.call_name_resolver.resolve(y_describe_call_expr.value)
        assert y_describe_name == "pandas.DataFrame.iloc.describe"

        x_describe_call_expr = find_node(ast.body, is_included_filter=string_match("X.describe"))
        x_describe_name = state.call_name_resolver.resolve(x_describe_call_expr.value)
        assert x_describe_name == "pandas.DataFrame.describe"


class TestCallNameResolutionThroughAliases(DilleCheckerTestCase):
    """Calls made through an alias of an object resolve to the endpoint of the object that the alias refers to."""

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_resolves_calls_made_through_an_alias(self) -> None:
        # Each case binds `model` to the forest or the regression, and lists the endpoint of `model.fit`.
        cases = [
            ("model = rf", "sklearn.ensemble.RandomForestClassifier.fit"),
            ("model, other = rf, lr", "sklearn.ensemble.RandomForestClassifier.fit"),
            ("other, model = rf, lr", "sklearn.linear_model.LogisticRegression.fit"),
            ("alias, other = rf, lr\nmodel = alias", "sklearn.ensemble.RandomForestClassifier.fit"),
        ]
        for aliasing, expected_endpoint in cases:
            source = dedent("""
                import sklearn.ensemble
                import sklearn.linear_model

                rf = sklearn.ensemble.RandomForestClassifier()
                lr = sklearn.linear_model.LogisticRegression()
                __ALIASING__
                _ = model.fit(X, y)
                """)
            # Replacing the placeholder after `dedent` keeps multi-line aliasing from breaking its common indentation.
            source = source.replace("__ALIASING__", aliasing)
            # The walked tree is used, rather than a copy, as the resolver looks up the traces of its nodes.
            ast = astroid.parse(source)
            self.walk(ast)
            fit_call = find_node(ast.body, is_included_filter=string_match("model.fit(")).value

            endpoint = self.checker.state.call_name_resolver.resolve(fit_call)

            assert endpoint == expected_endpoint, aliasing


class TestCallNameResolutionOfColumnAttributes(DilleCheckerTestCase):
    """
    A column that is read as an attribute (e.g., `data.x1`) has the type of its subscript (`data["x1"]`), so that the
    methods called on it resolve to the same endpoints (#181). Only an attribute of a frame that isn't a method is decided
    to be a column, as deciding it requests the frame's columns. The frame has the columns `x1`, `x2`, `x3`, `color` and
    `size`.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_resolves_the_methods_of_a_column_attribute_like_those_of_its_subscript(self) -> None:
        ast = self._walk_frame_source(steps="""
            selected = data["x1"]
            by_subscript = selected.astype(dtype)
            by_attribute = data.x1.astype(dtype)
            column = data.x1
            by_alias = column.astype(dtype)
            """)
        subscript_call = find_node(ast.body, string_match("by_subscript = ")).value

        subscript_endpoint = self.checker.state.call_name_resolver.resolve(subscript_call)

        # TODO: A column is a Series, so this should be `pandas.Series.astype` (#102).
        assert subscript_endpoint == "pandas.DataFrame.astype"
        for statement in ["by_attribute = ", "by_alias = "]:
            call = find_node(ast.body, string_match(statement)).value

            endpoint = self.checker.state.call_name_resolver.resolve(call)

            assert endpoint == subscript_endpoint, statement

    def test_resolves_other_attributes_without_requesting_columns(self) -> None:
        ast = self._walk_frame_source(steps="""
            selected = data["x1"]
            unique = selected.unique()
            shape = (-1, 1)
            reshaped = data.values.reshape(shape)
            model = sklearn.ensemble.RandomForestClassifier()
            order = model.feature_importances_.argsort()
            """)
        cases = [
            # TODO: A column is a Series, so this should be `pandas.Series.unique` (#102).
            ("unique = ", "pandas.DataFrame.unique", "a called attribute, also a method of a Series"),
            ("reshaped = ", "pandas.DataFrame.values.reshape", "an attribute of a frame"),
            (
                "order = ",
                "sklearn.ensemble.RandomForestClassifier.feature_importances_.argsort",
                "an attribute of an object other than a frame",
            ),
        ]
        for statement, expected_endpoint, case in cases:
            call = find_node(ast.body, string_match(statement)).value

            # Requesting the columns would fail for the forest, and for a frame without data.
            with patch.object(
                PropertyResolver, attribute="get_property", side_effect=AssertionError("A property was requested.")
            ):
                endpoint = self.checker.state.call_name_resolver.resolve(call)

            assert endpoint == expected_endpoint, case

    def _walk_frame_source(self, *, steps: str) -> astroid.nodes.Module:
        """Walks a script that loads the frame `data` and then runs `steps`, and returns the walked AST."""
        source = dedent(f"""
            import pandas
            import sklearn.ensemble
            data_path = r"{get_dataset_path("mixed_dataset_with_missing_values")}"
            data = pandas.read_csv(data_path)
            dtype = "float64"
            """)
        source += dedent(steps)
        # The walked tree is used, rather than a copy, as the resolver looks up the traces of its nodes.
        ast = astroid.parse(source)
        self.walk(ast)
        return ast
