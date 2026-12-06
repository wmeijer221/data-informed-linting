from textwrap import dedent

import astroid

from dille.astroid_tools.call_name_resolver import CallNameResolver
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase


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
    # A rule prefix that no rule has, so that walking a script only traces it.
    TARGET_RULES = ["NO-RULES"]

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
