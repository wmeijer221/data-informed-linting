from pathlib import Path
from textwrap import dedent

from astroid import nodes

from dille.ast_transformation.transform import preprocess_pycode
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_USE_VALIDATION_DATA_ID = "RFC-0207"
_USE_VALIDATION_DATA_ID_PATTERN = f"{_USE_VALIDATION_DATA_ID}-.*"


class TestUseValidationData(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_allows_evaluation_on_train_test_split_data_loaded_from_csv(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_evaluation_without_predicting_on_test_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_train)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Assign = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)

    def test_allows_evaluation_with_k_fold_cross_validation(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X[test_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_prediction_on_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            model.predict(X)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Expr = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)

    def test_allows_prediction_on_distinct_validation_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X_train = pandas.read_csv("training_data.csv")
            X_validation = pandas.read_csv("validation_data.csv")

            y_train = pandas.read_csv("training_labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_prediction_on_alias_of_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
            training_data = X
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(training_data, y)
            model.predict(X)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Expr = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)

    def test_allows_scoring_with_k_fold_cross_validation_on_numpy_data(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("dataset.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X[test_indices], y[test_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_scoring_on_separate_validation_data_after_k_fold_training(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("dataset.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            X_validation = numpy.loadtxt("validation_dataset.csv", delimiter=",")
            y_validation = numpy.loadtxt("validation_labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_scoring_on_scaled_distinct_validation_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X_train = pandas.read_csv("training_data.csv")
            y_train = pandas.read_csv("training_labels.csv")
            X_validation = pandas.read_csv("validation_data.csv")
            y_validation = pandas.read_csv("validation_labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_validation_scaled = scaler.transform(X_validation)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y_train)
            model.score(X_validation_scaled, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_scoring_on_scaled_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            X_validation_scaled = scaler.transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            model.score(X_validation_scaled, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, score.value)

        assert_adds_messages(self, expected)

    def test_reports_scoring_on_unscaled_training_data_after_fitting_on_scaled_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            X_validation = X
            model.score(X_validation, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, score.value)

        assert_adds_messages(self, expected)

    def test_allows_scoring_on_distinct_validation_data_after_fitting_on_scaled_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            y_validation = pandas.read_csv("validation_labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            X_validation = pandas.read_csv("validation_dataset.csv")
            model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_scoring_on_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            model.score(X, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, score.value)

        assert_adds_messages(self, expected)

    def test_allows_same_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            train_data = train_data.drop(columns=["Name"])
            test_data = test_data.drop(columns=["Name"])
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(train_data, y)
            predictions = model.predict(test_data)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_method_on_distinct_rows_of_one_file(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            df = pandas.read_csv("dataset.csv")
            train_df = df.iloc[:800]
            valid_df = df.iloc[800:]
            X_train = train_df.drop(["Class"], axis=1)
            X_valid = valid_df.drop(["Class"], axis=1)
            y_train = train_df["Class"]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_valid)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_argumentless_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.to_numpy()
            X_test = test_data.to_numpy()
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_single_argument_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.fillna(0)
            X_test = test_data.fillna(0)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_method_on_attributes_of_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.values.astype("float32")
            X_test = test_data.values.astype("float32")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_in_place_method_on_distinct_files(self, tmp_path: Path) -> None:
        # The in-place calls only reach the rule as assignments after the analysis preprocessing.
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            train_data.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)
            test_data = pandas.read_csv("test.csv")
            test_data.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)
            features = ["Sex", "Pclass", "Fare"]
            X = pandas.get_dummies(train_data[features])
            X_test = pandas.get_dummies(test_data[features])
            y = train_data["Survived"]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            predictions = model.predict(X_test)
            """)
        preprocessed_source, _ = preprocess_pycode(source, tmp_path)
        self.walk_script(preprocessed_source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_same_method_on_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_train = X.drop(columns=["Class"])
            X_validation = X.drop(columns=["Class"])
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_validation)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Assign = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)


class TestUseValidationDataContainingTrainingData(DilleCheckerTestCase):
    """Evaluated data that contains the training data (e.g., `predict(X)` after `fit(X.iloc[:800])`) is not distinct."""

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_prediction_on_all_data_after_fitting_on_a_fold(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("dataset.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.predict_proba(X)
            """)
        ast = self.walk_script(source)

        self._assert_reported_at(ast, evaluation="model.predict_proba(X)")

    def test_reports_prediction_on_all_data_after_fitting_on_a_slice(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X.iloc[:800], y.iloc[:800])
            model.predict(X)
            """)
        ast = self.walk_script(source)

        self._assert_reported_at(ast, evaluation="model.predict(X)")

    def test_reports_prediction_on_training_data_after_fitting_on_a_sample(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X_train = pandas.read_csv("train.csv")
            y_train = pandas.read_csv("train_labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train.sample(frac=0.9, random_state=0), y_train.sample(frac=0.9, random_state=0))
            model.predict(X_train)
            """)
        ast = self.walk_script(source)

        self._assert_reported_at(ast, evaluation="model.predict(X_train)")

    def test_reports_prediction_on_concatenated_training_and_test_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(pandas.concat([X_train, X_test]))
            """)
        ast = self.walk_script(source)

        self._assert_reported_at(ast, evaluation="model.predict(pandas.concat")

    def test_reports_prediction_on_unsplit_data_after_fitting_on_a_split(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X)
            """)
        ast = self.walk_script(source)

        self._assert_reported_at(ast, evaluation="model.predict(X)")

    def test_reports_prediction_on_data_that_training_rows_are_selected_from(self) -> None:
        training_data_expressions = [
            "X[:800]",
            "X.head(800)",
            "X.tail(200)",
            'X.loc[X["a"] > 0]',
            'X.query("a > 0")',
            "X.dropna()",
            "X.drop_duplicates()",
            "X.drop(index=[0, 1])",
            "X.to_numpy(dtype=float)",
            "X.values[:800]",
        ]
        for training_data in training_data_expressions:
            ast = self.walk_script(_containment_source(training_data=training_data, evaluated_data="X"))

            self._assert_reported_at(ast, evaluation="model.predict(X)")

    def test_reports_prediction_on_concatenations_of_the_training_data(self) -> None:
        evaluated_data_expressions = [
            "pandas.concat([X_train, X_test], ignore_index=True)",
            "numpy.concatenate([X_train, X_test], axis=0)",
            "numpy.vstack([X_train, X_test])",
        ]
        for evaluated_data in evaluated_data_expressions:
            ast = self.walk_script(_containment_source(training_data="X_train", evaluated_data=evaluated_data))

            self._assert_reported_at(ast, evaluation=f"model.predict({evaluated_data})")

    def test_reports_prediction_on_concatenated_data_after_preprocessing(self, tmp_path: Path) -> None:
        # The analysis preprocessing moves the list of concatenated frames into a variable of its own.
        source = _containment_source(training_data="X_train", evaluated_data="pandas.concat([X_train, X_test])")
        preprocessed_source, _ = preprocess_pycode(source, tmp_path)
        self.walk_script(preprocessed_source)

        expected = RegexMessageTest(_USE_VALIDATION_DATA_ID_PATTERN)
        assert_adds_messages(self, expected, ignore_position=True)

    def test_allows_prediction_on_held_out_fold_selected_with_iloc(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            columns = ["a", "b"]
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X.iloc[train_indices][columns], y.iloc[train_indices])
                model.predict(X.iloc[test_indices][columns])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_prediction_on_disjoint_selections_of_the_same_data(self) -> None:
        cases = [
            ("X.iloc[:800]", "X.iloc[800:]"),
            ("X[:800]", "X[800:]"),
            ("X.head(800)", "X.tail(200)"),
            ('X.query("a > 0")', 'X.query("a <= 0")'),
            ('X.loc[X["year"] < 2020]', 'X.loc[X["year"] >= 2020]'),
            ("X_train", "X_test"),
            ('X_train[["a", "b"]]', 'X_test[["a", "b"]]'),
        ]
        for training_data, evaluated_data in cases:
            self.walk_script(_containment_source(training_data=training_data, evaluated_data=evaluated_data))

            assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_slices_of_concatenated_train_and_test_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train = pandas.read_csv("train.csv")
            test = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            combined = pandas.concat([train, test])
            n_train = 800
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(combined[:n_train], y)
            model.predict(combined[n_train:])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_refitting_on_all_labelled_data_and_predicting_on_test_file(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_submission = pandas.read_csv("test.csv")
            X_train, X_valid, y_train, y_valid = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(pandas.concat([X_train, X_valid]), pandas.concat([y_train, y_valid]))
            model.predict(X_submission)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_indexer_on_a_reassigned_name(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            y = pandas.read_csv("labels.csv")
            indices = [0, 1, 2]
            X = pandas.read_csv("train.csv")
            X_train = X.iloc[indices]
            X = pandas.read_csv("test.csv")
            X_test = X.iloc[indices]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_prediction_on_a_subset_of_the_training_data(self) -> None:
        # Evaluated data that holds only some of the training rows overlaps with the training data instead, which is left
        # to the rule for overlapping training and test data (S2), as concatenating train and test data has this shape.
        self.walk_script(_containment_source(training_data="X", evaluated_data="X.iloc[:200]"))

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def _assert_reported_at(self, ast: nodes.Module, *, evaluation: str) -> None:
        statement: nodes.Expr = find_node(ast.body, string_match(evaluation))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, statement.value)
        assert_adds_messages(self, expected)


def _containment_source(*, training_data: str, evaluated_data: str) -> str:
    source = dedent(f"""
        import numpy
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection

        X = pandas.read_csv("dataset.csv")
        y = pandas.read_csv("labels.csv")
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
        model = sklearn.ensemble.RandomForestClassifier()
        model.fit({training_data}, y)
        model.predict({evaluated_data})
        """)
    return source
