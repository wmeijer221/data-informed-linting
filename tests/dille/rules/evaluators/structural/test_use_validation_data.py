from pathlib import Path
from textwrap import dedent

from astroid import nodes

from dille.ast_transformation.transform import preprocess_pycode
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

_USE_VALIDATION_DATA_ID = "RFC-0207"
_USE_VALIDATION_DATA_ID_PATTERN = f"{_USE_VALIDATION_DATA_ID}-.*"

# Calls that evaluate the fitted model on `evaluated_data`.
_PREDICTION = "model.predict(evaluated_data)"
_EVALUATIONS = [_PREDICTION, "model.predict_proba(evaluated_data)", "model.score(evaluated_data, y)"]

# Preprocessing of the training and of the evaluated data: by a fitted transformer, a function, or a method of the data.
_PREPROCESSING = [
    ("scaler.transform({data})", "scaler.transform({data})"),
    ("scaler.fit_transform({data})", "scaler.transform({data})"),
    ("scaler.transform({data})", "{data}"),
    ("{data}", "scaler.transform({data})"),
    ("numpy.log({data})", "numpy.log({data})"),
    ('{data}.drop(columns=["Name"])', '{data}.drop(columns=["Name"])'),
    ("{data}.fillna(0)", "{data}.fillna(0)"),
    ("{data}.to_numpy()", "{data}.to_numpy()"),
    ('{data}.values.astype("float32")', '{data}.values.astype("float32")'),
]


class TestUseValidationData(DilleCheckerTestCase):
    """
    Evaluation on the training data and on distinct data, with each evaluation method. The other test classes evaluate
    with `predict` only, as the evaluation method doesn't change which data is compared.
    """

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_training_data(self) -> None:
        cases = [("X", "X"), ("X_train", "X_train")]
        for evaluation in _EVALUATIONS:
            for training_data, evaluated_data in cases:
                source = _source(setup="", training_data=training_data, evaluated_data=evaluated_data, evaluation=evaluation)

                _assert_reports(self, source, evaluation=evaluation)

    def test_allows_evaluation_on_distinct_data(self) -> None:
        cases = [("X_train", "X_test"), ("X", "X_validation")]
        for evaluation in _EVALUATIONS:
            for training_data, evaluated_data in cases:
                source = _source(setup="", training_data=training_data, evaluated_data=evaluated_data, evaluation=evaluation)

                _assert_allows(self, source)

    def test_reports_evaluation_on_training_data_of_the_latest_fit(self) -> None:
        source = _refit_source(evaluated_data="X_train")

        _assert_reports(self, source, evaluation="model.predict(X_train)")

    def test_allows_evaluation_on_training_data_of_earlier_fits_and_other_models(self) -> None:
        source = _refit_source(evaluated_data="X_test")

        _assert_allows(self, source)


class TestUseValidationDataWithPreprocessing(DilleCheckerTestCase):
    """
    Preprocessing keeps the rows of the data: preprocessed training data is still the training data, and distinct data
    that is preprocessed alike is still distinct.
    """

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_preprocessed_training_data(self) -> None:
        for training_preprocessing, evaluated_preprocessing in _PREPROCESSING:
            source = _preprocessed_source(
                training_rows="X",
                evaluated_rows="X",
                training_preprocessing=training_preprocessing,
                evaluated_preprocessing=evaluated_preprocessing,
            )

            _assert_reports(self, source, evaluation=_PREDICTION)

    def test_allows_evaluation_on_preprocessed_distinct_data(self) -> None:
        cases = [("X", "X_validation"), ("X.iloc[:800]", "X.iloc[800:]")]
        for training_preprocessing, evaluated_preprocessing in _PREPROCESSING:
            for training_rows, evaluated_rows in cases:
                source = _preprocessed_source(
                    training_rows=training_rows,
                    evaluated_rows=evaluated_rows,
                    training_preprocessing=training_preprocessing,
                    evaluated_preprocessing=evaluated_preprocessing,
                )

                _assert_allows(self, source)

    def test_allows_evaluation_on_preprocessed_rows_that_overlap_with_the_training_rows(self) -> None:
        # Rows that overlap only partly are left to S2, as without preprocessing (see `TestUseValidationDataWithRowSelections`).
        for training_preprocessing, evaluated_preprocessing in _PREPROCESSING:
            source = _preprocessed_source(
                training_rows="X.iloc[:800]",
                evaluated_rows="X.iloc[600:]",
                training_preprocessing=training_preprocessing,
                evaluated_preprocessing=evaluated_preprocessing,
            )

            _assert_allows(self, source)

    def test_allows_identical_in_place_preprocessing_of_distinct_files(self, tmp_path: Path) -> None:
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

        _assert_allows(self, preprocessed_source)


class TestUseValidationDataWithRowSelections(DilleCheckerTestCase):
    """
    Evaluated data that contains the training data (e.g., `predict(X)` after `fit(X.iloc[:800])`) isn't distinct from it.
    Evaluated data that holds only some of the training rows overlaps with the training data instead, which is left to
    the rule for overlapping training and test data (S2), as concatenating train and test data has this shape.
    """

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_data_that_the_training_rows_are_selected_from(self) -> None:
        training_data_expressions = [
            "X_train",
            "X[:800]",
            "X.iloc[:800]",
            'X.loc[X["a"] > 0]',
            "X.values[:800]",
            "X.head(800)",
            "X.tail(200)",
            "X.sample(frac=0.9, random_state=0)",
            'X.query("a > 0")',
            "X.dropna()",
            "X.drop_duplicates()",
            "X.drop(index=[0, 1])",
            "X.to_numpy(dtype=float)",
        ]
        for training_data in training_data_expressions:
            source = _source(setup="", training_data=training_data, evaluated_data="X", evaluation=_PREDICTION)

            _assert_reports(self, source, evaluation=_PREDICTION)

    def test_reports_evaluation_on_concatenations_that_contain_the_training_data(self) -> None:
        concatenations = [
            "pandas.concat(frames)",
            "pandas.concat(frames, ignore_index=True)",
            "numpy.concatenate(frames, axis=0)",
            "numpy.vstack(frames)",
        ]
        # The training data is concatenated itself, or its rows are selected from a dataset that is concatenated.
        cases = [("frames = [X_train, X_test]", "X_train"), ("frames = [X, X_validation]", "X.iloc[:800]")]
        for concatenation in concatenations:
            for setup, training_data in cases:
                source = _source(setup=setup, training_data=training_data, evaluated_data=concatenation, evaluation=_PREDICTION)

                _assert_reports(self, source, evaluation=_PREDICTION)

    def test_allows_evaluation_on_data_that_is_disjoint_from_the_training_data(self) -> None:
        cases = [
            ("", "X.iloc[:800]", "X.iloc[800:]"),
            ("", "X[:800]", "X[800:]"),
            ("", "X.head(800)", "X.tail(200)"),
            ("", 'X.query("a > 0")', 'X.query("a <= 0")'),
            ("", 'X.loc[X["year"] < 2020]', 'X.loc[X["year"] >= 2020]'),
            ("", 'X_train[["a", "b"]]', 'X_test[["a", "b"]]'),
            ("frames = [X, X_validation]\ncombined = pandas.concat(frames)", "combined[:800]", "combined[800:]"),
            ("frames = [X_train, X_test]", "pandas.concat(frames)", "X_validation"),
            # The same selection of a name that is reassigned in between.
            ("indices = [0, 1, 2]\nX_first = X.iloc[indices]\nX = X_validation", "X_first", "X.iloc[indices]"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _source(setup=setup, training_data=training_data, evaluated_data=evaluated_data, evaluation=_PREDICTION)

            _assert_allows(self, source)

    def test_allows_evaluation_on_some_of_the_training_rows(self) -> None:
        cases = [
            ("", "X", "X.iloc[:200]"),
            ("", "X.iloc[:800]", "X.iloc[600:]"),
            ("frames = [X_train, X_test]", "pandas.concat(frames)", "X_test"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _source(setup=setup, training_data=training_data, evaluated_data=evaluated_data, evaluation=_PREDICTION)

            _assert_allows(self, source)


class TestUseValidationDataInKFoldCrossValidation(DilleCheckerTestCase):
    """Evaluation in a manual K-fold loop, on pandas frames and on NumPy arrays (`X = X.to_numpy()`)."""

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_the_training_fold(self) -> None:
        cases = [
            ("", "X.iloc[train_indices]", "X.iloc[train_indices]"),
            ("X = X.to_numpy()", "X[train_indices]", "X[train_indices]"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _k_fold_source(setup=setup, training_data=training_data, evaluated_data=evaluated_data)

            _assert_reports(self, source, evaluation=_PREDICTION)

    def test_reports_evaluation_on_all_data(self) -> None:
        cases = [
            ("", "X.iloc[train_indices]", "X"),
            ("X = X.to_numpy()", "X[train_indices]", "X"),
            (
                "scaler = sklearn.preprocessing.StandardScaler()",
                "scaler.fit_transform(X.iloc[train_indices])",
                "scaler.transform(X)",
            ),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _k_fold_source(setup=setup, training_data=training_data, evaluated_data=evaluated_data)

            _assert_reports(self, source, evaluation=_PREDICTION)

    def test_allows_evaluation_on_the_held_out_fold(self) -> None:
        cases = [
            ("", "X.iloc[train_indices]", "X.iloc[test_indices]"),
            ("X = X.to_numpy()", "X[train_indices]", "X[test_indices]"),
            ('columns = ["a", "b"]', "X.iloc[train_indices][columns]", "X.iloc[test_indices][columns]"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _k_fold_source(setup=setup, training_data=training_data, evaluated_data=evaluated_data)

            _assert_allows(self, source)

    def test_allows_evaluation_on_separate_validation_data(self) -> None:
        cases = [
            ("", "X.iloc[train_indices]", "X_validation"),
            ("X = X.to_numpy()", "X[train_indices]", "X_validation"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _k_fold_source(setup=setup, training_data=training_data, evaluated_data=evaluated_data)

            _assert_allows(self, source)


def _assert_reports(test_case: DilleCheckerTestCase, source: str, *, evaluation: str) -> None:
    """Walk `source`, and assert that the rule reports only the statement that holds `evaluation`."""
    ast = test_case.walk_script(source)
    statement: nodes.Assign = find_node(ast.body, string_match(evaluation))
    expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, statement.value)
    assert_adds_messages_strict(test_case, expected)


def _assert_allows(test_case: DilleCheckerTestCase, source: str) -> None:
    test_case.walk_script(source)
    assert_not_adds_messages_with_pattern(test_case, _USE_VALIDATION_DATA_ID_PATTERN)


def _preprocessed_source(
    *, training_rows: str, evaluated_rows: str, training_preprocessing: str, evaluated_preprocessing: str
) -> str:
    """A script that preprocesses `training_rows` and `evaluated_rows`, and fits and predicts on the results."""
    setup = dedent(f"""
        training_rows = {training_rows}
        evaluated_rows = {evaluated_rows}
        scaler = sklearn.preprocessing.StandardScaler()
        _ = scaler.fit(training_rows)
        """)
    source = _source(
        setup=setup,
        training_data=training_preprocessing.format(data="training_rows"),
        evaluated_data=evaluated_preprocessing.format(data="evaluated_rows"),
        evaluation=_PREDICTION,
    )
    return source


def _source(*, setup: str, training_data: str, evaluated_data: str, evaluation: str) -> str:
    """
    A script that fits a model on `training_data` and evaluates it on `evaluated_data` with `evaluation`, after `setup`.
    The rule compares only the data passed as `X`, so the model is fit and scored on the labels `y` throughout.
    """
    source = dedent("""
        import numpy
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection
        import sklearn.preprocessing

        X = pandas.read_csv("dataset.csv")
        y = pandas.read_csv("labels.csv")
        X_validation = pandas.read_csv("validation_dataset.csv")
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
        __SETUP__
        training_data = __TRAINING_DATA__
        evaluated_data = __EVALUATED_DATA__
        model = sklearn.ensemble.RandomForestClassifier()
        _ = model.fit(training_data, y)
        result = __EVALUATION__
        """)
    # Replacing the placeholders after `dedent` keeps multi-line setups from breaking its common indentation.
    source = source.replace("__SETUP__", setup)
    source = source.replace("__TRAINING_DATA__", training_data)
    source = source.replace("__EVALUATED_DATA__", evaluated_data)
    source = source.replace("__EVALUATION__", evaluation)
    return source


def _refit_source(*, evaluated_data: str) -> str:
    """A script that refits a model on `X_train` after fitting it on `X_test`, and then fits another model on `X_test`."""
    source = dedent(f"""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection

        X = pandas.read_csv("dataset.csv")
        y = pandas.read_csv("labels.csv")
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
        model = sklearn.ensemble.RandomForestClassifier()
        other_model = sklearn.ensemble.RandomForestClassifier()
        _ = model.fit(X_test, y_test)
        _ = model.fit(X_train, y_train)
        _ = other_model.fit(X_test, y_test)
        predictions = model.predict({evaluated_data})
        """)
    return source


def _k_fold_source(*, setup: str, training_data: str, evaluated_data: str) -> str:
    """A script that fits a model on `training_data` and predicts on `evaluated_data` in each fold, after `setup`."""
    source = dedent("""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection
        import sklearn.preprocessing

        X = pandas.read_csv("dataset.csv")
        y = pandas.read_csv("labels.csv")
        X_validation = pandas.read_csv("validation_dataset.csv")
        __SETUP__
        model = sklearn.ensemble.RandomForestClassifier()
        splitter = sklearn.model_selection.KFold(n_splits=5)
        for train_indices, test_indices in splitter.split(X):
            training_data = __TRAINING_DATA__
            training_labels = y.iloc[train_indices]
            evaluated_data = __EVALUATED_DATA__
            _ = model.fit(training_data, training_labels)
            predictions = model.predict(evaluated_data)
        """)
    # Replacing the placeholders after `dedent` keeps multi-line setups from breaking its common indentation.
    source = source.replace("__SETUP__", setup)
    source = source.replace("__TRAINING_DATA__", training_data)
    source = source.replace("__EVALUATED_DATA__", evaluated_data)
    return source
