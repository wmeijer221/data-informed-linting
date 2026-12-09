from textwrap import dedent

from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS
from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

MULTIPLE_COMPARISONS_ID = "SKM-0201"
MULTIPLE_COMPARISONS_ID_PATTERN = f"{MULTIPLE_COMPARISONS_ID}-.*"

# Splits the data that the models in `TestMultipleComparisonsWithReusedPredictionNames` are fitted and evaluated on.
_REUSED_PREDICTION_NAME_SETUP = dedent("""
    import pandas
    import sklearn.ensemble
    import sklearn.metrics
    import sklearn.model_selection
    import sklearn.neighbors

    X = pandas.read_csv("features.csv")
    y = pandas.read_csv("labels.csv")
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
    """)


class TestMultipleComparisons(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [MULTIPLE_COMPARISONS_ID]

    def test_allow_one_algorithm_evaluated_on_test_data(self) -> None:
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
            sklearn.metrics.accuracy_score(y_test, predictions)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_report_cross_model_comparisons_with_same_classifier(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparisons_with_same_classifier_and_variable_names(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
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
            predictions_a = model.predict(X_test)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions_b = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparison_with_same_classifier_and_variable_names_with_different_hyperparameters(
        self,
    ) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier(n_estimators=100)
            model.fit(X_train, y_train)
            predictions_a = model.predict(X_test)
            model = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            model.fit(X_train, y_train)
            predictions_b = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparisons_different_variable_names(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.f1_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN,
                node=find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in ("accuracy_score", "f1_score")
        ]
        assert_adds_messages(self, *expected)

    def test_reports_cross_model_comparison_with_only_classification_reports(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model_a = sklearn.ensemble.RandomForestClassifier()
            _fitted_a = model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            _fitted_b = model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            report_a = sklearn.metrics.classification_report(y_test, predictions_a)
            report_b = sklearn.metrics.classification_report(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for call in find_k_nodes(ast.body, 2, string_match("sklearn.metrics.classification_report"))
        ]
        assert_adds_messages_strict(self, *expected)

    def test_allows_one_algorithm_evaluated_with_non_scalar_reports(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            _fitted = model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            report = sklearn.metrics.classification_report(y_test, predictions)
            matrix = sklearn.metrics.confusion_matrix(y_test, predictions)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_allow_two_model_evaluations_with_different_test_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            X_test_a = pandas.read_csv("test_a_features.csv")
            y_test_a = pandas.read_csv("test_a_labels.csv")
            X_test_b = pandas.read_csv("test_b_features.csv")
            y_test_b = pandas.read_csv("test_b_labels.csv")
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test_a)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test_b)
            sklearn.metrics.accuracy_score(y_test_a, predictions_a)
            sklearn.metrics.accuracy_score(y_test_b, predictions_b)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_report_cross_model_evaluations_with_different_preprocessing_types(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.impute
            import sklearn.metrics
            import sklearn.model_selection
            import sklearn.preprocessing

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            scaler = sklearn.preprocessing.StandardScaler()
            imputer = sklearn.impute.SimpleImputer()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(scaler.fit_transform(X_train), y_train)
            predictions_a = model_a.predict(scaler.transform(X_test))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(imputer.fit_transform(X_train), y_train)
            predictions_b = model_b.predict(imputer.transform(X_test))
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for call in find_k_nodes(ast.body, 2, string_match("sklearn.metrics.accuracy_score"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_evaluation_with_different_preprocessing_step_counts(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.impute
            import sklearn.metrics
            import sklearn.model_selection
            import sklearn.preprocessing

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            scaler = sklearn.preprocessing.StandardScaler()
            imputer = sklearn.impute.SimpleImputer()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(scaler.fit_transform(imputer.fit_transform(X_train)), y_train)
            predictions_a = model_a.predict(scaler.transform(imputer.transform(X_test)))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(imputer.fit_transform(X_train), y_train)
            predictions_b = model_b.predict(imputer.transform(X_test))
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for call in find_k_nodes(ast.body, 2, string_match("sklearn.metrics.accuracy_score"))
        ]
        assert_adds_messages(self, *expected)

    def test_allow_cross_model_evaluations_with_different_sources(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection
            import sklearn.preprocessing

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            y_test_a = pandas.read_csv("test_a_labels.csv")
            y_test_b = pandas.read_csv("test_b_labels.csv")
            test_a = pandas.read_csv("test_a.csv")
            test_b = pandas.read_csv("test_b.csv")
            scaler_a = sklearn.preprocessing.StandardScaler()
            scaler_b = sklearn.preprocessing.StandardScaler()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(scaler_a.fit_transform(test_a))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(scaler_b.fit_transform(test_b))
            sklearn.metrics.accuracy_score(y_test_a, predictions_a)
            sklearn.metrics.accuracy_score(y_test_b, predictions_b)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_reports_cross_model_comparisons_on_test_data_transformed_like_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y_train = pandas.read_csv("train_labels.csv")
            y_test = pandas.read_csv("test_labels.csv")
            X_train = train_data.drop(columns=["id"])
            X_test = test_data.drop(columns=["id"])
            model_a = sklearn.ensemble.RandomForestClassifier()
            _ = model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            _ = model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            accuracy_a = sklearn.metrics.accuracy_score(y_test, predictions_a)
            accuracy_b = sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        accuracy_calls = find_k_nodes(
            ast.body, k=2, is_included_filter=string_match(search_string="sklearn.metrics.accuracy_score")
        )
        expected = [
            RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=call.value)
            for call in accuracy_calls
        ]

        assert_adds_messages_strict(self, *expected)

    def test_allows_cross_model_evaluations_on_distinct_test_data_transformed_alike(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics

            train_data = pandas.read_csv("train.csv")
            test_data_a = pandas.read_csv("test_a.csv")
            test_data_b = pandas.read_csv("test_b.csv")
            y_train = pandas.read_csv("train_labels.csv")
            y_test_a = pandas.read_csv("test_a_labels.csv")
            y_test_b = pandas.read_csv("test_b_labels.csv")
            X_train = train_data.drop(columns=["id"])
            X_test_a = test_data_a.drop(columns=["id"])
            X_test_b = test_data_b.drop(columns=["id"])
            model_a = sklearn.ensemble.RandomForestClassifier()
            _ = model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test_a)
            model_b = sklearn.ensemble.RandomForestClassifier()
            _ = model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test_b)
            accuracy_a = sklearn.metrics.accuracy_score(y_test_a, predictions_a)
            accuracy_b = sklearn.metrics.accuracy_score(y_test_b, predictions_b)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_allow_evaluate_one_algorithm_with_multiple_metrics(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in ALL_EVALUATION_METRIC_FUNCTIONS)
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

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)

    def test_allow_manual_kfold_evaluations_of_one_algorithm(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = numpy.loadtxt("features.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=2)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X[test_indices])
                sklearn.metrics.accuracy_score(y[test_indices], predictions)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)


class TestMultipleComparisonsInSafeMode(DilleCheckerTestCase):
    # Crashes are part of the behaviour under test: a call whose analysis crashes must not disrupt the others.
    RUN_SAFE = True
    TARGET_RULES = [MULTIPLE_COMPARISONS_ID]

    def test_reports_comparison_after_call_with_unsupported_prediction(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model_cv = sklearn.ensemble.RandomForestClassifier()
            predictions_cv = sklearn.model_selection.cross_val_predict(model_cv, X, y)
            score_cv = sklearn.metrics.accuracy_score(y, predictions_cv)
            model_a = sklearn.ensemble.RandomForestClassifier()
            _fitted_a = model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            _fitted_b = model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            score_a = sklearn.metrics.accuracy_score(y_test, predictions_a)
            score_b = sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN,
                node=find_node(ast.body, string_match(f"score_{name} = ")).value,
            )
            for name in ("a", "b")
        ]
        assert_adds_messages_strict(self, *expected)


class TestMultipleComparisonsWithReusedPredictionNames(DilleCheckerTestCase):
    """
    Each model is scored right after its predictions are made, and every model stores its predictions in the same name,
    which is the most common way that notebooks compare models (#114). Only the later evaluation of a comparison is
    expected: the earlier one is evaluated before the later model is traced, so whether it is reported is left open
    (#153).
    """

    RUN_SAFE = False
    TARGET_RULES = [MULTIPLE_COMPARISONS_ID]

    def test_reports_later_evaluation_of_models_compared_through_one_prediction_name(self) -> None:
        # The names of the two models, which are reused in the last case, and the metrics that score them.
        cases = [
            ("knn", "forest", "accuracy_score", "accuracy_score"),
            ("knn", "forest", "accuracy_score", "f1_score"),
            ("model", "model", "accuracy_score", "accuracy_score"),
        ]
        for first_model, second_model, first_metric, second_metric in cases:
            evaluations = dedent(f"""
                {first_model} = sklearn.neighbors.KNeighborsClassifier()
                _ = {first_model}.fit(X_train, y_train)
                predictions = {first_model}.predict(X_test)
                first_score = sklearn.metrics.{first_metric}(y_test, predictions)
                {second_model} = sklearn.ensemble.RandomForestClassifier()
                _ = {second_model}.fit(X_train, y_train)
                predictions = {second_model}.predict(X_test)
                second_score = sklearn.metrics.{second_metric}(y_test, predictions)
                """)
            ast = self.walk_script(_REUSED_PREDICTION_NAME_SETUP + evaluations)
            second_evaluation = find_node(ast.body, string_match("second_score = "))
            expected = RegexMessageTest.from_node(msg_id_pattern=MULTIPLE_COMPARISONS_ID_PATTERN, node=second_evaluation.value)

            assert_adds_messages(self, expected)

    def test_allows_evaluations_of_one_model_through_one_prediction_name(self) -> None:
        # The methods that make the predictions, and the metrics that score them.
        cases = [
            ("predict", "accuracy_score", "predict_proba", "roc_auc_score"),
            ("predict", "accuracy_score", "predict", "f1_score"),
        ]
        for first_method, first_metric, second_method, second_metric in cases:
            evaluations = dedent(f"""
                model = sklearn.ensemble.RandomForestClassifier()
                _ = model.fit(X_train, y_train)
                predictions = model.{first_method}(X_test)
                first_score = sklearn.metrics.{first_metric}(y_test, predictions)
                predictions = model.{second_method}(X_test)
                second_score = sklearn.metrics.{second_metric}(y_test, predictions)
                """)
            self.walk_script(_REUSED_PREDICTION_NAME_SETUP + evaluations)

            assert_not_adds_messages_with_pattern(self, MULTIPLE_COMPARISONS_ID_PATTERN)
