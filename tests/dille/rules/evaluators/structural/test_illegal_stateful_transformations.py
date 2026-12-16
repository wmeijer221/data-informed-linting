from textwrap import dedent

import pytest

from dille.rules.evaluators.sklearn_endpoint_sets import ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_ILLEGAL_TRANNSFORMATION_ID = "TTS-0201"

# Required constructor arguments, referring to names defined in the test script.
_CONSTRUCTOR_ARGUMENTS = {
    "sklearn.ensemble.StackingClassifier": "classifiers",
    "sklearn.ensemble.StackingRegressor": "regressors",
    "sklearn.ensemble.VotingClassifier": "classifiers",
    "sklearn.ensemble.VotingRegressor": "regressors",
    "sklearn.feature_selection.RFE": "classifier",
    "sklearn.feature_selection.RFECV": "classifier",
    "sklearn.feature_selection.SelectFromModel": "classifier",
    "sklearn.feature_selection.SequentialFeatureSelector": "classifier",
    "sklearn.model_selection.GridSearchCV": "classifier, param_grid",
    "sklearn.model_selection.RandomizedSearchCV": "classifier, param_grid",
}
# Endpoints listed in the endpoint set that do not exist in scikit-learn; a script calling them is invalid.
_NONEXISTENT_ENDPOINTS = {
    "sklearn.model_selection.GridSearchCV.fit_transform",
    "sklearn.model_selection.RandomizedSearchCV.fit_transform",
}
_EXISTING_ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS = sorted(ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS - _NONEXISTENT_ENDPOINTS)


class TestIllegalTransformations(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_ILLEGAL_TRANNSFORMATION_ID]

    @pytest.mark.parametrize("transformation_endpoint", _EXISTING_ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS)
    def test_all_illegal_stateful_transformation_endpoints_are_reported(self, transformation_endpoint: str) -> None:
        transformer_type, method = transformation_endpoint.rsplit(".", maxsplit=1)
        constructor_args = _CONSTRUCTOR_ARGUMENTS.get(transformer_type, "")
        source = dedent("""
            import pandas
            import sklearn.cluster
            import sklearn.cross_decomposition
            import sklearn.decomposition
            import sklearn.ensemble
            from sklearn.experimental import enable_iterative_imputer
            import sklearn.feature_extraction.text
            import sklearn.feature_selection
            import sklearn.impute
            import sklearn.isotonic
            import sklearn.kernel_approximation
            import sklearn.manifold
            import sklearn.model_selection
            import sklearn.neighbors
            import sklearn.preprocessing
            import sklearn.random_projection
            import sklearn.tree

            X = pandas.read_csv("my_data.csv")
            y = pandas.read_csv("my_labels.csv")

            classifier = sklearn.tree.DecisionTreeClassifier()
            regressor = sklearn.tree.DecisionTreeRegressor()
            classifiers = [("tree", classifier)]
            regressors = [("tree", regressor)]
            param_grid = {"max_depth": [1, 2]}
            """)
        source += f"transformer = {transformer_type}({constructor_args})\n"
        source += f"X = transformer.{method}(X, y)\n"
        source += "X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)\n"
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_stateful_transformation_before_split_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_legal_transformation_before_split_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            encoder = sklearn.preprocessing.LabelEncoder()
            y = encoder.fit_transform(y)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)

    @pytest.mark.parametrize("encoder", ["OneHotEncoder", "OrdinalEncoder"])
    def test_predictor_encoder_before_split_is_allowed(self, encoder: str) -> None:
        source = dedent(f"""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            encoder = sklearn.preprocessing.{encoder}()
            X = encoder.fit_transform(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)

    def test_illegal_transformation_before_legal_transformation_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            encoder = sklearn.preprocessing.LabelEncoder()
            X = scaler.fit_transform(X[["x1"]])
            X = encoder.fit_transform(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_after_split_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            scaler = sklearn.preprocessing.StandardScaler()
            X_train = scaler.fit_transform(X_train)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)

    def test_transformation_on_unrelated_data_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            unrelated = pandas.read_csv('my_unrelated_data.csv')
            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            unrelated = scaler.fit_transform(unrelated)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)

    def test_each_illegal_split_input_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_file.csv')
            x = X[['x']]
            y = X[['y']]
            z = X[['z']]

            scaler_x = sklearn.preprocessing.StandardScaler()
            scaler_y = sklearn.preprocessing.StandardScaler()
            scaler_z = sklearn.preprocessing.StandardScaler()
            x = scaler_x.fit_transform(x)
            y = scaler_y.fit_transform(y)
            z = scaler_z.fit_transform(z)
            a_train, a_test, b_train, b_test, c_train, c_test = sklearn.model_selection.train_test_split(x, y, z)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        expected = RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value)
        assert_adds_messages(self, expected, expected, expected)

    def test_transformation_before_selected_feature_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X = X[["x1"]]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_on_single_column_before_split_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            X["x1"] = scaler.fit_transform(X[["x1"]])
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_on_single_column_assigned_as_attribute_before_split_is_reported(self) -> None:
        # Whether `X.x1` is a column depends on the frame's columns, so the script loads a dataset.
        source = dedent(f"""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv(r"{get_dataset_path("mixed_dataset_with_missing_values")}")
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            X.x1 = scaler.fit_transform(X[["x1"]])
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_on_unselected_feature_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X = X[["x2"]]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)

    def test_transformation_before_named_selected_feature_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            cols = ["x1"]
            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[cols])
            X = X[cols]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(_ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_before_named_unselected_feature_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing
            import pandas

            X = pandas.read_csv('my_data.csv')
            y = pandas.read_csv('my_labels.csv')

            transformed_cols = ["x1"]
            selected_cols = ["x2"]
            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[transformed_cols])
            X = X[selected_cols]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _ILLEGAL_TRANNSFORMATION_ID)
