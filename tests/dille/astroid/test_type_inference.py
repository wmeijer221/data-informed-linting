import astroid.nodes as nodes
from pylint.testutils import CheckerTestCase

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.astroid.call_name_resolver import CallNameResolver

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match


class TestSklearnLogisticRegression(CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_resolve_from_import(self):
        ast = load_data_based_script_as_ast(
            "simple_logit", ["spearman_correlated_data"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        acc_score_call_assign = find_node(
            ast.body, is_included_filter=string_match('accuracy_score'))
        acc_score_name = resolver.resolve(acc_score_call_assign.value)
        assert acc_score_name == "sklearn.metrics.accuracy_score"

        lr_constr_assign = find_node(
            ast.body, is_included_filter=string_match('LogisticRegression'))
        lr_constr_name = resolver.resolve(lr_constr_assign.value)
        assert lr_constr_name == "sklearn.linear_model.LogisticRegression"

        split_call_assign = find_node(
            ast.body, is_included_filter=string_match('train_test_split')
        )
        split_name = resolver.resolve(split_call_assign.value)
        assert split_name == "sklearn.model_selection.train_test_split"

        read_csv_call_assign = find_node(
            ast.body, is_included_filter=string_match('pandas.read_csv')
        )
        read_csv_call_assign = resolver.resolve(read_csv_call_assign.value)
        assert read_csv_call_assign == "pandas.read_csv"

    def test_resolve_from_name(self):
        ast = load_data_based_script_as_ast("simple_logit", [
                                             "spearman_correlated_data"])

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        lr_predict_call_assign = find_node(
            ast.body, is_included_filter=string_match('model.predict')
        )
        lr_predict_name = resolver.resolve(lr_predict_call_assign.value)
        assert lr_predict_name == "sklearn.linear_model.LogisticRegression.predict"

        lr_fit_call_expr = find_node(
            ast.body, is_included_filter=string_match('model.fit')
        )
        split_name = resolver.resolve(lr_fit_call_expr.value)
        assert split_name == "sklearn.linear_model.LogisticRegression.fit"

    def test_resolve_from_return_type(self):
        ast = load_data_based_script_as_ast(
            "simple_dataframe_dropna", ["numeric_uniform_dataset"]
        )

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        read_cvs_call_assign = find_node(ast.body, is_included_filter=string_match('read_csv'))
        read_csv_name = resolver.resolve(read_cvs_call_assign.value)
        assert read_csv_name == "pandas.read_csv"

        dropna_call_assign = find_node(ast.body, is_included_filter=string_match('df.dropna'))
        dropna_name = resolver.resolve(dropna_call_assign.value)
        assert dropna_name == "pandas.DataFrame.dropna"

        describe_call_expr = find_node(ast.body, is_included_filter=string_match('df.describe'))
        describe_name = resolver.resolve(describe_call_expr.value)
        assert describe_name == "pandas.DataFrame.describe"

    def test_resolve_from_subscript_return_type(self):
        ast = load_data_based_script_as_ast(
            "simple_series_dropna", ["numeric_uniform_dataset", "binary_labels"]
        )

        self.walk(ast)

        self.checker: DatasetApiConflictChecker
        data_tracer = self.checker._data_tracer

        resolver = CallNameResolver(data_tracer=data_tracer)

        read_csv_call_assign = find_node(ast.body, is_included_filter=string_match('read_csv'))
        read_csv_name = resolver.resolve(read_csv_call_assign.value)
        assert read_csv_name == "pandas.read_csv"

        # TODO: This is technically incorrect, and really should be `pandas.Series.dropna`;
        # ditto for the next assertion. See the note in `type_inference.py` for details.
        dropna_call_assign = find_node(ast.body, is_included_filter=string_match('X.dropna'))
        dropna_name = resolver.resolve(dropna_call_assign.value)
        assert dropna_name == "pandas.DataFrame.dropna"

        # TODO: This is not correct either as the iloc should not be there.
        y_describe_call_expr = find_node(ast.body, is_included_filter=string_match('y.describe'))
        y_describe_name = resolver.resolve(y_describe_call_expr.value)
        assert y_describe_name == "pandas.DataFrame.iloc.describe"

        x_describe_call_expr = find_node(ast.body, is_included_filter=string_match("X.describe"))
        x_describe_name = resolver.resolve(x_describe_call_expr.value)
        assert x_describe_name == "pandas.DataFrame.describe"
