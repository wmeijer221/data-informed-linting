from textwrap import dedent

from dille.rules.evaluators.sklearn_endpoint_sets import (
    CLASSIFICATION_METRIC_FUNCTIONS,
    CLASSIFICATION_SCORING_FUNCTIONS,
    REGRESSION_METRIC_FUNCTIONS,
    REGRESSION_SCORING_FUNCTIONS,
)
from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_strict,
    assert_not_adds_any_messages,
    assert_not_adds_messages_with_pattern,
)

_MODEL_SELECTION_ENDPOINTS = dict(
    cross_val_score="sklearn.model_selection.cross_val_score(model, X, y, scoring={scoring!r})",
    cross_validate="sklearn.model_selection.cross_validate(model, X, y, scoring={scoring!r})",
    GridSearchCV="sklearn.model_selection.GridSearchCV(model, {{}}, scoring={scoring!r})",
    RandomizedSearchCV="sklearn.model_selection.RandomizedSearchCV(model, {{}}, scoring={scoring!r})",
    learning_curve="sklearn.model_selection.learning_curve(model, X, y, scoring={scoring!r})",
    permutation_test_score="sklearn.model_selection.permutation_test_score(model, X, y, scoring={scoring!r})",
    validation_curve=(
        "sklearn.model_selection.validation_curve(model, X, y, "
        "param_name='max_depth', param_range=[1, 2], scoring={scoring!r})"
    ),
)

_RFC_INVALID_METRICS = "RFC-0206"
_RFC_INVALID_METRICS_PATTERN = f"{_RFC_INVALID_METRICS}-.*"
_DTR_INVALID_METRICS = "DTR-0201"
_DTR_INVALID_METRICS_PATTERN = f"{_DTR_INVALID_METRICS}-.*"

_RFC_INVALID_SCORE = "RFC-0208"
_RFC_INVALID_SCORE_PATTERN = f"{_RFC_INVALID_SCORE}-.*"
_DTR_INVALID_SCORE = "DTR-0202"
_DTR_INVALID_SCORE_PATTERN = f"{_DTR_INVALID_SCORE}-.*"

# Compares every metric call with the others in the module, so it resolves the predictions of later calls ahead of time.
_MULTIPLE_COMPARISONS = "SKM-0201"


# TODO: Split this test module into two: one for scoring metrics and one for evaluation metrics.
class TestEvaluationMetricsAndScoringMetrics(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_RFC_INVALID_METRICS, _RFC_INVALID_SCORE, _DTR_INVALID_METRICS, _DTR_INVALID_SCORE]

    def test_report_regression_metrics_on_classifier_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                _RFC_INVALID_METRICS_PATTERN,
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in REGRESSION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_allow_classification_metrics_on_classifier_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS)
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, _RFC_INVALID_METRICS_PATTERN)

    def test_report_classification_metrics_on_regressor_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS)
        source = dedent("""
            import pandas
            import sklearn.metrics
            import sklearn.tree
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                _DTR_INVALID_METRICS_PATTERN,
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in CLASSIFICATION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_allow_regression_metrics_on_regressor_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import pandas
            import sklearn.metrics
            import sklearn.tree
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, _DTR_INVALID_METRICS_PATTERN)

    def test_allows_ranking_metrics_on_classifier_and_regressor_predictions(self) -> None:
        # Ranking metrics are neither classification nor regression metrics, so neither task may reject them.
        ranking_metrics = (
            "coverage_error",
            "dcg_score",
            "label_ranking_average_precision_score",
            "label_ranking_loss",
            "ndcg_score",
        )
        calls = "\n".join(
            f"{metric}_{predictor} = sklearn.metrics.{metric}(y_test, {predictor}_predictions)"
            for metric in ranking_metrics
            for predictor in ("classifier", "regressor")
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection
            import sklearn.tree

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            classifier = sklearn.ensemble.RandomForestClassifier()
            _fitted_classifier = classifier.fit(X_train, y_train)
            classifier_predictions = classifier.predict(X_test)
            regressor = sklearn.tree.DecisionTreeRegressor()
            _fitted_regressor = regressor.fit(X_train, y_train)
            regressor_predictions = regressor.predict(X_test)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, _RFC_INVALID_METRICS_PATTERN, _DTR_INVALID_METRICS_PATTERN)

    def test_report_regression_scoring_function_on_classifier_predictions(self) -> None:
        calls = "\n".join(
            f"{_MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in _MODEL_SELECTION_ENDPOINTS
            for score_method in REGRESSION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += calls
        ast = self.walk_script(source)
        expected = list()
        for endpoint in _MODEL_SELECTION_ENDPOINTS:
            endpoint_nodes = find_k_nodes(
                ast.body,
                len(REGRESSION_SCORING_FUNCTIONS),
                string_match(f"{endpoint}(model"),
            )
            expected.extend(
                RegexMessageTest.from_node(_RFC_INVALID_SCORE_PATTERN, endpoint_node.value) for endpoint_node in endpoint_nodes
            )
        assert_adds_messages_strict(self, *expected)

    def test_allow_classification_scoring_function_on_classifier_predictions(self) -> None:
        calls = "\n".join(
            f"{_MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in _MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, _RFC_INVALID_SCORE_PATTERN)

    def test_report_classification_scoring_function_on_regression_predictions(self) -> None:
        calls = "\n".join(
            f"{_MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in _MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.tree
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.tree.DecisionTreeRegressor()
            """)
        source += calls
        ast = self.walk_script(source)
        expected = list()
        for endpoint in _MODEL_SELECTION_ENDPOINTS:
            endpoint_nodes = find_k_nodes(
                ast.body,
                len(CLASSIFICATION_SCORING_FUNCTIONS),
                string_match(f"{endpoint}(model"),
            )
            expected.extend(
                RegexMessageTest.from_node(_DTR_INVALID_SCORE_PATTERN, endpoint_node.value) for endpoint_node in endpoint_nodes
            )
        assert_adds_messages_strict(self, *expected)

    def test_allow_regression_scoring_function_on_regression_predictions(self) -> None:
        calls = "\n".join(
            f"{_MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in _MODEL_SELECTION_ENDPOINTS
            for score_method in REGRESSION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.tree
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.tree.DecisionTreeRegressor()
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, _DTR_INVALID_SCORE_PATTERN)

    def test_allow_unrelated_regression_metric(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_other, unrelated_predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import pandas
            import sklearn.metrics
            import sklearn.tree

            X_train = pandas.read_csv("features.csv")
            y_train = pandas.read_csv("labels.csv")
            y_other = pandas.read_csv("other_labels.csv")
            unrelated_predictions = pandas.read_csv("other_predictions.csv")
            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_any_messages(self)

    def test_allow_unrelated_invalid_scoring_function(self) -> None:
        calls = "\n".join(
            f"{_MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in _MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import joblib
            import pandas
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = joblib.load("unrelated_model.joblib")
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_any_messages(self)


class TestEvaluationMetricsWithReusedPredictionNames(DilleCheckerTestCase):
    """
    Each model is scored right after its predictions are made, and every model stores its predictions in the same name.
    A metric is checked against the model whose predictions the name holds at the metric's call. SKM-0201 is enabled as
    well, because it resolves the name at the later call ahead of time, while the name still holds the earlier model's
    predictions; that resolution must not change what RFC-0206 sees there (#155).
    """

    RUN_SAFE = False
    TARGET_RULES = [_RFC_INVALID_METRICS, _MULTIPLE_COMPARISONS]

    def test_reports_regression_metric_on_classifier_predictions_after_regressor_predictions(self) -> None:
        source = _reused_prediction_name_source(
            first_model="sklearn.linear_model.LinearRegression",
            first_metric="mean_squared_error",
            second_model="sklearn.ensemble.RandomForestClassifier",
            second_metric="mean_squared_error",
        )
        ast = self.walk_script(source)
        second_evaluation = find_node(ast.body, string_match("second_score = "))
        expected = RegexMessageTest.from_node(msg_id_pattern=_RFC_INVALID_METRICS_PATTERN, node=second_evaluation.value)

        # SKM-0201 reports the comparison of the two models as well.
        assert_adds_messages(self, expected)

    def test_allows_regression_metric_on_regressor_predictions_after_classifier_predictions(self) -> None:
        source = _reused_prediction_name_source(
            first_model="sklearn.ensemble.RandomForestClassifier",
            first_metric="accuracy_score",
            second_model="sklearn.linear_model.LinearRegression",
            second_metric="mean_squared_error",
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _RFC_INVALID_METRICS_PATTERN)


def _reused_prediction_name_source(*, first_model: str, first_metric: str, second_model: str, second_metric: str) -> str:
    """A script that fits two models, and scores the predictions of each, stored in the same name, right after they're made."""
    source = dedent(f"""
        import pandas
        import sklearn.ensemble
        import sklearn.linear_model
        import sklearn.metrics
        import sklearn.model_selection

        X = pandas.read_csv("features.csv")
        y = pandas.read_csv("labels.csv")
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
        first_model = {first_model}()
        _ = first_model.fit(X_train, y_train)
        predictions = first_model.predict(X_test)
        first_score = sklearn.metrics.{first_metric}(y_test, predictions)
        second_model = {second_model}()
        _ = second_model.fit(X_train, y_train)
        predictions = second_model.predict(X_test)
        second_score = sklearn.metrics.{second_metric}(y_test, predictions)
        """)
    return source
