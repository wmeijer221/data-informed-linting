"""
The scripts in these tests are written in the shape that the analysis preprocessing gives a script before the checker sees
it, as `walk_script` doesn't preprocess them. Hence, every call is assigned (e.g., `_ = model.fit(X, y)`, which a script
would typically write as a bare call), data that is passed to a call is a name (e.g., `frames` in `pandas.concat(frames)`),
and a subscript is assigned to a name of its own before it is subscripted again or a method is called on it. Literal
arguments (e.g., `"dataset.csv"`) stay inline, as assigning them to a name doesn't change what the rule compares.
"""

from textwrap import dedent

from astroid import nodes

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

# Preprocessing of the training data and of the evaluated data: by a fitted transformer, a function, or a method of the
# data, applied to both or to one of them. Methods that take arguments (e.g., `fillna(0)`) are only applied to both, as
# applying them to one of them hides evaluation on the training data, which is a known false negative (#131).
_PREPROCESSING = [
    ("scaler.transform({data})", "scaler.transform({data})"),
    ("scaler.fit_transform({data})", "scaler.transform({data})"),
    ("scaler.transform({data})", "{data}"),
    ("{data}", "scaler.transform({data})"),
    ("numpy.log({data})", "numpy.log({data})"),
    ("numpy.log({data})", "{data}"),
    ("{data}", "numpy.log({data})"),
    ("{data}.to_numpy()", "{data}.to_numpy()"),
    ("{data}.to_numpy()", "{data}"),
    ("{data}", "{data}.to_numpy()"),
    ('{data}.drop(columns=["Name"])', '{data}.drop(columns=["Name"])'),
    ("{data}.fillna(0)", "{data}.fillna(0)"),
    ('{data}.values.astype("float32")', '{data}.values.astype("float32")'),
]

# The formats of the data in a K-fold loop, as the setup that converts the data and the indexer that selects the rows of a
# fold: pandas frames, whose rows are selected with `iloc`, and NumPy arrays.
_FOLD_FORMATS = [("", "X.iloc"), ("X = X.to_numpy()\nX_validation = X_validation.to_numpy()", "X")]

# Fits of `model` and `other_model`, some through an alias (as unrolling a loop over models binds the loop variable to each
# model), and the name that `model` is evaluated through. Each case fits `model` on `X` last; its earlier fits and the fits
# of `other_model` are on `X_validation`.
_ALIASED_FITS = [
    ("estimator = model\n_ = estimator.fit(X, y)", "model"),
    ("_ = model.fit(X, y)\nestimator = model", "estimator"),
    ("estimator, other_estimator = model, other_model\n_ = estimator.fit(X, y)", "model"),
    ("_ = model.fit(X_validation, y)\nestimator = model\n_ = estimator.fit(X, y)", "model"),
    ("estimator = model\n_ = estimator.fit(X, y)\nestimator = other_model\n_ = estimator.fit(X_validation, y)", "model"),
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
        cases = [
            ("X", "X_validation"),
            ("X.iloc[:800]", "X.iloc[800:]"),
            # Rows that overlap with the training rows are left to the rule for overlapping training and test data (S2), as
            # they are without preprocessing (see `TestUseValidationDataWithRowSelections`).
            ("X.iloc[:800]", "X.iloc[600:]"),
        ]
        for training_preprocessing, evaluated_preprocessing in _PREPROCESSING:
            for training_rows, evaluated_rows in cases:
                source = _preprocessed_source(
                    training_rows=training_rows,
                    evaluated_rows=evaluated_rows,
                    training_preprocessing=training_preprocessing,
                    evaluated_preprocessing=evaluated_preprocessing,
                )

                _assert_allows(self, source)


class TestUseValidationDataWithRowSelections(DilleCheckerTestCase):
    """
    Selections of rows of one dataset, and concatenations of datasets. Evaluated data that holds a dataset that the
    training rows are selected from contains the training data (e.g., `predict(X)` after `fit(X.iloc[:800])`), so it isn't
    distinct from it. The rule doesn't compare which rows other selections hold: whether they overlap with the training
    rows is left to the rule for overlapping training and test data (S2).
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

    def test_allows_evaluation_on_data_that_the_training_rows_are_not_selected_from(self) -> None:
        cases = [
            # Disjoint selections of the same dataset.
            ("", "X.iloc[:800]", "X.iloc[800:]"),
            ("", "X[:800]", "X[800:]"),
            ("", "X.head(800)", "X.tail(200)"),
            ("", 'X_train[["a", "b"]]', 'X_test[["a", "b"]]'),
            ("frames = [X, X_validation]\ncombined = pandas.concat(frames)", "combined[:800]", "combined[800:]"),
            # Selections with inverse conditions. The rule doesn't check that the conditions are each other's inverse: the
            # evaluated selection is allowed because it is neither the training data (its condition differs) nor a dataset
            # that the training rows are selected from (that is only `X`). Any other condition on `X` is allowed as well,
            # including one that selects some of the training rows.
            ("", 'X.query("a > 0")', 'X.query("a <= 0")'),
            ("", 'X.loc[X["year"] < 2020]', 'X.loc[X["year"] >= 2020]'),
            # Selections that overlap with the training rows, which are left to the rule for overlapping training and test
            # data (S2).
            ("", "X.iloc[:800]", "X.iloc[600:]"),
            ("", "X.sample(frac=0.8, random_state=0)", "X.sample(frac=0.2, random_state=0)"),
            # Training data concatenated from other datasets, and the same selection of a name that is reassigned in between.
            ("frames = [X_train, X_test]", "pandas.concat(frames)", "X_validation"),
            ("indices = [0, 1, 2]\nX_first = X.iloc[indices]\nX = X_validation", "X_first", "X.iloc[indices]"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _source(setup=setup, training_data=training_data, evaluated_data=evaluated_data, evaluation=_PREDICTION)

            _assert_allows(self, source)

    def test_allows_evaluation_on_a_subset_of_the_training_data(self) -> None:
        # Evaluated data that holds only some of the training rows overlaps with the training data, which is left to S2, as
        # concatenating training and test data has this shape.
        cases = [
            ("", "X", "X.iloc[:200]"),
            ("frames = [X_train, X_test]", "pandas.concat(frames)", "X_test"),
        ]
        for setup, training_data, evaluated_data in cases:
            source = _source(setup=setup, training_data=training_data, evaluated_data=evaluated_data, evaluation=_PREDICTION)

            _assert_allows(self, source)


class TestUseValidationDataInKFoldCrossValidation(DilleCheckerTestCase):
    """Evaluation in a manual K-fold loop, on pandas frames and on NumPy arrays, with and without scaling in each fold."""

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_the_training_fold(self) -> None:
        cases = [
            ("training_fold", "training_fold"),
            ("scaler.fit_transform(training_fold)", "scaler.transform(training_fold)"),
        ]
        for setup, indexer in _FOLD_FORMATS:
            for training_data, evaluated_data in cases:
                source = _k_fold_source(
                    setup=setup, indexer=indexer, training_data=training_data, evaluated_data=evaluated_data
                )

                _assert_reports(self, source, evaluation=_PREDICTION)

    def test_reports_evaluation_on_all_data(self) -> None:
        cases = [("training_fold", "X"), ("scaler.fit_transform(training_fold)", "scaler.transform(X)")]
        for setup, indexer in _FOLD_FORMATS:
            for training_data, evaluated_data in cases:
                source = _k_fold_source(
                    setup=setup, indexer=indexer, training_data=training_data, evaluated_data=evaluated_data
                )

                _assert_reports(self, source, evaluation=_PREDICTION)

    def test_allows_evaluation_on_the_held_out_fold(self) -> None:
        cases = [
            ("training_fold", "held_out_fold"),
            ("scaler.fit_transform(training_fold)", "scaler.transform(held_out_fold)"),
        ]
        for setup, indexer in _FOLD_FORMATS:
            for training_data, evaluated_data in cases:
                source = _k_fold_source(
                    setup=setup, indexer=indexer, training_data=training_data, evaluated_data=evaluated_data
                )

                _assert_allows(self, source)

    def test_allows_evaluation_on_separate_validation_data(self) -> None:
        cases = [
            ("training_fold", "X_validation"),
            ("scaler.fit_transform(training_fold)", "scaler.transform(X_validation)"),
        ]
        for setup, indexer in _FOLD_FORMATS:
            for training_data, evaluated_data in cases:
                source = _k_fold_source(
                    setup=setup, indexer=indexer, training_data=training_data, evaluated_data=evaluated_data
                )

                _assert_allows(self, source)


class TestUseValidationDataThroughAliases(DilleCheckerTestCase):
    """
    The model is fitted or evaluated through an alias of its name. The training data is that of the model's last fit through
    any of its names, and not that of another model that one of these names refers to at another time.
    """

    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_reports_evaluation_on_training_data_through_an_alias(self) -> None:
        for fits, evaluated in _ALIASED_FITS:
            source = _aliased_source(fits=fits, evaluated=evaluated, evaluated_data="X")

            _assert_reports(self, source, evaluation=f"{evaluated}.predict(X)")

    def test_allows_evaluation_on_distinct_data_through_an_alias(self) -> None:
        for fits, evaluated in _ALIASED_FITS:
            source = _aliased_source(fits=fits, evaluated=evaluated, evaluated_data="X_validation")

            _assert_allows(self, source)


def _assert_reports(test_case: DilleCheckerTestCase, source: str, *, evaluation: str) -> None:
    """Walk `source`, and assert that the rule reports only the statement that holds `evaluation`."""
    ast = test_case.walk_script(source)
    statement: nodes.Assign = find_node(ast.body, string_match(evaluation))
    expected = RegexMessageTest.from_node(msg_id_pattern=_USE_VALIDATION_DATA_ID_PATTERN, node=statement.value)
    assert_adds_messages_strict(test_case, expected)


def _assert_allows(test_case: DilleCheckerTestCase, source: str) -> None:
    test_case.walk_script(source)
    assert_not_adds_messages_with_pattern(test_case, _USE_VALIDATION_DATA_ID_PATTERN)


def _preprocessed_source(
    *, training_rows: str, evaluated_rows: str, training_preprocessing: str, evaluated_preprocessing: str
) -> str:
    """A script that preprocesses `training_rows` and `evaluated_rows`, and fits and predicts on the results."""
    # The scaler is fitted beforehand for the preprocessing that only calls `transform`.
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


def _k_fold_source(*, setup: str, indexer: str, training_data: str, evaluated_data: str) -> str:
    """
    A script that selects the rows of each fold with `indexer`, after `setup`, and that fits a model on `training_data` and
    predicts on `evaluated_data` in each fold.
    """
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
        scaler = sklearn.preprocessing.StandardScaler()
        splitter = sklearn.model_selection.KFold(n_splits=5)
        for train_indices, test_indices in splitter.split(X):
            training_fold = __INDEXER__[train_indices]
            held_out_fold = __INDEXER__[test_indices]
            training_labels = y.iloc[train_indices]
            training_data = __TRAINING_DATA__
            evaluated_data = __EVALUATED_DATA__
            _ = model.fit(training_data, training_labels)
            predictions = model.predict(evaluated_data)
        """)
    # Replacing the placeholders after `dedent` keeps multi-line setups from breaking its common indentation.
    source = source.replace("__SETUP__", setup)
    source = source.replace("__INDEXER__", indexer)
    source = source.replace("__TRAINING_DATA__", training_data)
    source = source.replace("__EVALUATED_DATA__", evaluated_data)
    return source


def _aliased_source(*, fits: str, evaluated: str, evaluated_data: str) -> str:
    """A script that fits `model` and `other_model` with `fits`, and evaluates `evaluated` on `evaluated_data`."""
    source = dedent("""
        import pandas
        import sklearn.ensemble

        X = pandas.read_csv("dataset.csv")
        y = pandas.read_csv("labels.csv")
        X_validation = pandas.read_csv("validation_dataset.csv")
        model = sklearn.ensemble.RandomForestClassifier()
        other_model = sklearn.ensemble.RandomForestClassifier()
        __FITS__
        predictions = __EVALUATED__.predict(__EVALUATED_DATA__)
        """)
    # Replacing the placeholders after `dedent` keeps multi-line fits from breaking its common indentation.
    source = source.replace("__FITS__", fits)
    source = source.replace("__EVALUATED__", evaluated)
    source = source.replace("__EVALUATED_DATA__", evaluated_data)
    return source
