"""
S5 requires that the data a model predicts for is preprocessed like the data it was fitted on, so these tests compare the
preprocessing of the train data and of the test data in a script that fits a model on the one and predicts for the other.
"""

from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

_EQUIVALENT_PREPROCESSING_ID = "RFC-0202"
_EQUIVALENT_PREPROCESSING_ID_PATTERN = f"{_EQUIVALENT_PREPROCESSING_ID}-.*"

# The columns of the data in the column selection tests, so that selections can overlap partially.
_THREE_COLUMNS = '["x1", "x2", "x3"]'

# Preprocessing of all columns, and of one column that is assigned back to the data, as the preprocessing of the train
# data, equal preprocessing of the test data, and unequal preprocessing of the test data, which fits on the test data.
_PREPROCESSING = [
    (
        "all-columns",
        dedent("""
            scaler = sklearn.preprocessing.StandardScaler()
            Xtrain = scaler.fit_transform(Xtrain)
            """),
        "Xtest = scaler.transform(Xtest)",
        "Xtest = scaler.fit_transform(Xtest)",
    ),
    (
        "one-column",
        dedent("""
            scaler = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x1 = Xtrain[['x1']]
            Xtrain[['x1']] = scaler.fit_transform(tmp_Xtrain_x1)
            """),
        dedent("""
            tmp_Xtest_x1 = Xtest[['x1']]
            Xtest[['x1']] = scaler.transform(tmp_Xtest_x1)
            """),
        dedent("""
            tmp_Xtest_x1 = Xtest[['x1']]
            Xtest[['x1']] = scaler.fit_transform(tmp_Xtest_x1)
            """),
    ),
]

# Aliases of the train data and of the test data, which follow their preprocessing, as the alias of the train data, the
# alias of the test data, the data that the model is fitted on, and the data that it predicts for.
_ALIASES = [
    ("self-assigned-inference-data", "", "Xtest = Xtest", "Xtrain", "Xtest"),
    ("tuple-self-assigned-inference-data", "", "Xtest, ytest = Xtest, ytest", "Xtrain", "Xtest"),
    ("aliased-inference-data", "", "Xeval = Xtest", "Xtrain", "Xeval"),
    ("alias-chain-inference-data", "", "Xeval = Xtest\nXfinal = Xeval", "Xtrain", "Xfinal"),
    ("tuple-aliased-inference-data", "", "Xfit, Xeval = Xtrain, Xtest", "Xtrain", "Xeval"),
    ("aliased-tuple-alias-inference-data", "", "Xfit, Xeval = Xtrain, Xtest\nXfinal = Xeval", "Xtrain", "Xfinal"),
    ("self-assigned-train-data", "Xtrain = Xtrain", "", "Xtrain", "Xtest"),
    ("tuple-self-assigned-train-data", "Xtrain, ytrain = Xtrain, ytrain", "", "Xtrain", "Xtest"),
    ("aliased-train-data", "Xfit = Xtrain", "", "Xfit", "Xtest"),
    ("tuple-aliased-train-data", "Xfit, yfit = Xtrain, ytrain", "", "Xfit", "Xtest"),
]


class TestEquivalentPreprocessing(DilleCheckerTestCase):
    """
    One transformation of all columns of the train and the test data: by a transformer (stateful), which must be fitted
    on the train data only, or by a function (non-stateful).
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_equal_transformations(self) -> None:
        cases = [
            ("no-transformations", "", ""),
            (
                "fit-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "Xtest = scaler.transform(Xtest)",
            ),
            (
                "fit-then-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    scaler.fit(Xtrain)
                    Xtrain = scaler.transform(Xtrain)
                    """),
                "Xtest = scaler.transform(Xtest)",
            ),
            ("function-without-arguments", "Xtrain = numpy.log(Xtrain)", "Xtest = numpy.log(Xtest)"),
            ("function-with-arguments", "Xtrain = numpy.power(Xtrain, 10)", "Xtest = numpy.power(Xtest, 10)"),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_allows(self, source)

    def test_reports_unequal_transformations(self) -> None:
        cases = [
            (
                "missing-inference-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "",
            ),
            (
                "missing-train-transform",
                "scaler = sklearn.preprocessing.StandardScaler()",
                "Xtest = scaler.transform(Xtest)",
            ),
            (
                "fit-inference-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "Xtest = scaler.fit_transform(Xtest)",
            ),
            ("missing-inference-function", "Xtrain = numpy.log(Xtrain)", ""),
            ("missing-train-function", "", "Xtest = numpy.log(Xtest)"),
            ("different-function-arguments", "Xtrain = numpy.power(Xtrain, 2)", "Xtest = numpy.power(Xtest, 10)"),
            ("different-functions", "Xtrain = numpy.log(Xtrain)", "Xtest = numpy.sqrt(Xtest)"),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingWithColumnSelections(DilleCheckerTestCase):
    """
    Selections of columns that replace the data, with and without a transformation of the selection. Columns that are
    selected by equal lists are equal, also when the lists are assigned to different names.
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_equal_column_selections(self) -> None:
        cases = [
            ("selection", 'Xtrain = Xtrain[["x1"]]', 'Xtest = Xtest[["x1"]]'),
            (
                "transformed-selection",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest = scaler.transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "transformed-selection-of-named-columns",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    my_cols = ['x1']
                    tmp_Xtrain_x1 = Xtrain[my_cols]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    tmp_Xtest_x1 = Xtest[my_cols]
                    Xtest = scaler.transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "transformed-selections-of-equal-differently-named-columns",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    my_cols = ['x1']
                    tmp_Xtrain_x1 = Xtrain[my_cols]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    my_other_cols = ['x1']
                    tmp_Xtest_x1 = Xtest[my_other_cols]
                    Xtest = scaler.transform(tmp_Xtest_x1)
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, columns=_THREE_COLUMNS, name=name)

            _assert_allows(self, source)

    def test_reports_unequal_column_selections(self) -> None:
        cases = [
            ("no-overlap", "Xtrain = Xtrain[['x1']]", "Xtest = Xtest[['x2']]"),
            ("partial-overlap", "Xtrain = Xtrain[['x1', 'x2']]", "Xtest = Xtest[['x2', 'x3']]"),
            ("train-subset", "Xtrain = Xtrain[['x1']]", "Xtest = Xtest[['x1', 'x2']]"),
            ("train-superset", "Xtrain = Xtrain[['x1', 'x2']]", "Xtest = Xtest[['x1']]"),
            (
                "missing-train-transform",
                "scaler = sklearn.preprocessing.StandardScaler()",
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest = scaler.transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "missing-inference-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                "",
            ),
            (
                "fit-inference-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest = scaler.fit_transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "transformed-selections-of-different-named-columns",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    my_cols = ['x1']
                    tmp_Xtrain_x1 = Xtrain[my_cols]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    my_other_cols = ['x2']
                    tmp_Xtest_x2 = Xtest[my_other_cols]
                    Xtest = scaler.transform(tmp_Xtest_x2)
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, columns=_THREE_COLUMNS, name=name)

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingWithColumnAssignments(DilleCheckerTestCase):
    """
    Transformations of single columns that are assigned back to the data (e.g., `Xtrain[['x1']] = ...`), so that the
    data holds both transformed and untransformed columns. Each column must be transformed equally.
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_equal_column_transformations(self) -> None:
        cases = [
            (
                "one-column",
                dedent("""
                    first = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
                    """),
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "two-columns",
                dedent("""
                    first = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    tmp_Xtrain_x2 = Xtrain[['x2']]
                    Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
                    second = sklearn.preprocessing.StandardScaler()
                    Xtrain[['x2']] = second.fit_transform(tmp_Xtrain_x2)
                    """),
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                    Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_allows(self, source)

    def test_reports_unequal_transformation_of_one_of_two_columns(self) -> None:
        train_steps = dedent("""
            first = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x1 = Xtrain[['x1']]
            Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
            second = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x2 = Xtrain[['x2']]
            Xtrain[['x2']] = second.fit_transform(tmp_Xtrain_x2)
            """)
        test_steps = dedent("""
            tmp_Xtest_x1 = Xtest[['x1']]
            Xtest[['x1']] = first.transform(tmp_Xtest_x1)
            tmp_Xtest_x2 = Xtest[['x2']]
            Xtest[['x2']] = second.transform(tmp_Xtest_x2)
            """)
        cases = [
            (
                "same-first-missing-second",
                train_steps,
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                    """),
            ),
            (
                "missing-first-same-second",
                train_steps,
                dedent("""
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                    """),
            ),
            (
                "same-first-different-second",
                train_steps,
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.fit_transform(tmp_Xtest_x2)
                    """),
            ),
            (
                "different-first-same-second",
                train_steps,
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.fit_transform(tmp_Xtest_x1)
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                    """),
            ),
            (
                "swapped-columns",
                train_steps,
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = second.transform(tmp_Xtest_x1)
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = first.transform(tmp_Xtest_x2)
                    """),
            ),
            (
                "same-first-missing-train-second",
                dedent("""
                    first = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
                    second = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x2 = Xtrain[['x2']]
                    _fit_result = second.fit(tmp_Xtrain_x2)
                    """),
                test_steps,
            ),
        ]
        for name, case_train_steps, case_test_steps in cases:
            source = _pipeline_source(train_steps=case_train_steps, test_steps=case_test_steps, name=name)

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingInMultiStepPipelines(DilleCheckerTestCase):
    """Sequences of transformations, which must be equal step by step: in the same order, and each fitted on the train data."""

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    _TWO_TRAIN_STEPS = dedent("""
        first = sklearn.impute.SimpleImputer(strategy='median')
        Xtrain = first.fit_transform(Xtrain)
        second = sklearn.preprocessing.StandardScaler()
        Xtrain = second.fit_transform(Xtrain)
        """)
    _THREE_TRAIN_STEPS = dedent("""
        first = sklearn.impute.SimpleImputer(strategy='median')
        Xtrain = first.fit_transform(Xtrain)
        second = sklearn.preprocessing.StandardScaler()
        Xtrain = second.fit_transform(Xtrain)
        third = sklearn.preprocessing.Binarizer(threshold=0)
        Xtrain = third.fit_transform(Xtrain)
        """)

    def test_allows_equal_transformation_steps(self) -> None:
        cases = [
            (
                "two-steps",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    Xtest = first.transform(Xtest)
                    Xtest = second.transform(Xtest)
                    """),
            ),
            (
                "three-steps",
                self._THREE_TRAIN_STEPS,
                dedent("""
                    Xtest = first.transform(Xtest)
                    Xtest = second.transform(Xtest)
                    Xtest = third.transform(Xtest)
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_allows(self, source)

    def test_reports_unequal_transformation_steps(self) -> None:
        cases = [
            (
                "same-first-different-second",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    Xtest = first.transform(Xtest)
                    Xtest = second.fit_transform(Xtest)
                    """),
            ),
            (
                "different-first-same-second",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    Xtest = first.fit_transform(Xtest)
                    Xtest = second.transform(Xtest)
                    """),
            ),
            ("same-first-missing-second", self._TWO_TRAIN_STEPS, "Xtest = first.transform(Xtest)"),
            ("same-second-missing-first", self._TWO_TRAIN_STEPS, "Xtest = second.transform(Xtest)"),
            (
                "same-first-different-transform-second",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    second_2 = sklearn.preprocessing.StandardScaler()
                    Xtest = first.transform(Xtest)
                    second_2.fit(Xtest)
                    Xtest = second_2.transform(Xtest)
                    """),
            ),
            (
                "different-first-transform-same-second",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    first_2 = sklearn.impute.SimpleImputer(strategy='median')
                    first_2.fit(Xtest)
                    Xtest = first_2.transform(Xtest)
                    Xtest = second.transform(Xtest)
                    """),
            ),
            (
                "swapped-steps",
                self._TWO_TRAIN_STEPS,
                dedent("""
                    Xtest = second.transform(Xtest)
                    Xtest = first.transform(Xtest)
                    """),
            ),
            (
                "different-middle-of-three-steps",
                self._THREE_TRAIN_STEPS,
                dedent("""
                    Xtest = first.transform(Xtest)
                    Xtest = second.fit_transform(Xtest)
                    Xtest = third.transform(Xtest)
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingWithAliasedData(DilleCheckerTestCase):
    """
    Data that is assigned from another name, such as `Xeval = Xtest` or `Xtest = Xtest` (an alias), holds the same data
    as that name, so it has that name's preprocessing (#115). The canonical form of a loop over the data contains such
    aliases too (e.g., `_dil_wdl_data_0 = Xtest`). Changing data through an alias is not supported (#130), so the column
    assignments in these tests precede the aliases.
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_equal_preprocessing_of_aliased_data(self) -> None:
        for preprocessing_name, train_steps, equal_test_steps, _ in _PREPROCESSING:
            for name, train_alias, test_alias, fit_data, predict_data in _ALIASES:
                source = _pipeline_source(
                    train_steps=_aliased_steps(steps=train_steps, alias=train_alias),
                    test_steps=_aliased_steps(steps=equal_test_steps, alias=test_alias),
                    fit_steps=f"model.fit({fit_data}, ytrain)",
                    prediction=f"model.predict({predict_data})",
                    name=f"{preprocessing_name}-{name}",
                )

                _assert_allows(self, source)

    def test_reports_unequal_preprocessing_of_aliased_data(self) -> None:
        for preprocessing_name, train_steps, _, unequal_test_steps in _PREPROCESSING:
            # Test preprocessing that is missing, and test preprocessing that fits on the test data.
            for test_steps in ["", unequal_test_steps]:
                for name, train_alias, test_alias, fit_data, predict_data in _ALIASES:
                    source = _pipeline_source(
                        train_steps=_aliased_steps(steps=train_steps, alias=train_alias),
                        test_steps=_aliased_steps(steps=test_steps, alias=test_alias),
                        fit_steps=f"model.fit({fit_data}, ytrain)",
                        prediction=f"model.predict({predict_data})",
                        name=f"{preprocessing_name}-{name}",
                    )

                    _assert_reports_prediction(self, source)

    def test_reports_preprocessing_of_aliased_data_after_aliasing(self) -> None:
        # The alias holds the data at the time of aliasing, so a transformation that is assigned to the aliased name later
        # doesn't transform the alias.
        cases = [
            (
                "aliased-inference-data-before-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "Xeval = Xtest\nXtest = scaler.transform(Xtest)",
                "Xtrain",
                "Xeval",
            ),
            (
                "aliased-train-data-before-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xfit = Xtrain
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "Xtest = scaler.transform(Xtest)",
                "Xfit",
                "Xtest",
            ),
        ]
        for name, train_steps, test_steps, fit_data, predict_data in cases:
            source = _pipeline_source(
                train_steps=train_steps,
                test_steps=test_steps,
                fit_steps=f"model.fit({fit_data}, ytrain)",
                prediction=f"model.predict({predict_data})",
                name=name,
            )

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingInInlinedFunctions(DilleCheckerTestCase):
    """
    Self-defined functions, which the analysis preprocessing inlines: each call binds the argument and the return value
    to new names. The scripts are the canonical form of `def scale(data): return scaler.transform(data)`, or of a
    variant that fits the scaler, called on the train data, on the test data, or on both.
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_equal_function_calls(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                scaler = sklearn.preprocessing.StandardScaler()
                _fit_result = scaler.fit(Xtrain)
                data_0 = Xtrain
                return_0 = scaler.transform(data_0)
                Xtrain = return_0
                """),
            test_steps=dedent("""
                data_1 = Xtest
                return_1 = scaler.transform(data_1)
                Xtest = return_1
                """),
            name="called-on-train-and-inference-data",
        )

        _assert_allows(self, source)

    def test_reports_unequal_function_calls(self) -> None:
        cases = [
            (
                "called-on-train-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    _fit_result = scaler.fit(Xtrain)
                    data_0 = Xtrain
                    return_0 = scaler.transform(data_0)
                    Xtrain = return_0
                    """),
                "",
            ),
            (
                "called-on-inference-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    _fit_result = scaler.fit(Xtrain)
                    """),
                dedent("""
                    data_0 = Xtest
                    return_0 = scaler.transform(data_0)
                    Xtest = return_0
                    """),
            ),
            (
                "fitting-function-called-on-train-and-inference-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    data_0 = Xtrain
                    return_0 = scaler.fit_transform(data_0)
                    Xtrain = return_0
                    """),
                dedent("""
                    data_1 = Xtest
                    return_1 = scaler.fit_transform(data_1)
                    Xtest = return_1
                    """),
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)

            _assert_reports_prediction(self, source)


class TestEquivalentPreprocessingWithEstimatorsFittedThroughAliases(DilleCheckerTestCase):
    """
    Models and scalers that are fitted through an alias (e.g., `estimator = model` followed by `estimator.fit(...)`), whose
    fit S5 finds through the estimator's other names (#94). This includes the canonical form of a helper function that
    fits a model and returns it, which binds the model to new names.
    """

    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    _SCALED_TRAIN_DATA = dedent("""
        scaler = sklearn.preprocessing.StandardScaler()
        Xtrain = scaler.fit_transform(Xtrain)
        """)
    _SCALER_FITTED_THROUGH_ALIAS = dedent("""
        scaler = sklearn.preprocessing.StandardScaler()
        s = scaler
        _ = s.fit(Xtrain)
        Xtrain = scaler.transform(Xtrain)
        """)
    _MODEL_FITTED_THROUGH_ALIAS = "estimator = model\n_ = estimator.fit(Xtrain, ytrain)"
    # The canonical form of `trained = train(model, Xtrain, ytrain)`, which calls
    # `def train(estimator, features, labels): estimator.fit(features, labels); return estimator`.
    _MODEL_FITTED_IN_INLINED_FUNCTION = dedent("""
        estimator_0 = model
        features_0 = Xtrain
        labels_0 = ytrain
        _fit_result = estimator_0.fit(features_0, labels_0)
        return_0 = estimator_0
        trained = return_0
        """)

    def test_allows_equal_preprocessing_with_estimators_fitted_through_aliases(self) -> None:
        cases = [
            # (name, train steps, fit steps, test steps, prediction)
            (
                "model-fitted-through-alias",
                self._SCALED_TRAIN_DATA,
                self._MODEL_FITTED_THROUGH_ALIAS,
                "Xtest = scaler.transform(Xtest)",
                "model.predict(Xtest)",
            ),
            (
                "scaler-fitted-through-alias",
                self._SCALER_FITTED_THROUGH_ALIAS,
                "model.fit(Xtrain, ytrain)",
                "Xtest = scaler.transform(Xtest)",
                "model.predict(Xtest)",
            ),
        ]
        for name, train_steps, fit_steps, test_steps, prediction in cases:
            source = _pipeline_source(
                train_steps=train_steps,
                test_steps=test_steps,
                fit_steps=fit_steps,
                prediction=prediction,
                name=name,
            )

            _assert_allows(self, source)

    def test_reports_unequal_preprocessing_with_estimators_fitted_through_aliases(self) -> None:
        cases = [
            # (name, train steps, fit steps, test steps, prediction)
            (
                "model-fitted-through-alias-without-inference-transform",
                self._SCALED_TRAIN_DATA,
                self._MODEL_FITTED_THROUGH_ALIAS,
                "",
                "model.predict(Xtest)",
            ),
            (
                "model-fitted-in-inlined-function-without-inference-transform",
                self._SCALED_TRAIN_DATA,
                self._MODEL_FITTED_IN_INLINED_FUNCTION,
                "",
                "trained.predict(Xtest)",
            ),
            (
                "scaler-fitted-through-alias-refitted-on-inference-data",
                self._SCALER_FITTED_THROUGH_ALIAS,
                "model.fit(Xtrain, ytrain)",
                "_ = s.fit(Xtest)\nXtest = scaler.transform(Xtest)",
                "model.predict(Xtest)",
            ),
        ]
        for name, train_steps, fit_steps, test_steps, prediction in cases:
            source = _pipeline_source(
                train_steps=train_steps,
                test_steps=test_steps,
                fit_steps=fit_steps,
                prediction=prediction,
                name=name,
            )

            _assert_reports_prediction(self, source)


def _aliased_steps(*, steps: str, alias: str) -> str:
    """Returns `steps` followed by `alias`."""
    aliased_steps = dedent("""
        __STEPS__
        __ALIAS__
        """)
    # NOTE: Replace the placeholders after `dedent`, as values that span several lines break its common indentation.
    aliased_steps = aliased_steps.replace("__STEPS__", steps)
    aliased_steps = aliased_steps.replace("__ALIAS__", alias)
    return aliased_steps


def _assert_allows(test_case: DilleCheckerTestCase, source: str) -> None:
    """Walks `source`, and asserts that the rule reports nothing."""
    test_case.walk_script(source)
    assert_not_adds_messages_with_pattern(test_case, _EQUIVALENT_PREPROCESSING_ID_PATTERN)


def _assert_reports_prediction(test_case: DilleCheckerTestCase, source: str) -> None:
    """Walks `source`, and asserts that the rule reports the prediction only."""
    ast = test_case.walk_script(source)
    prediction = find_node(ast.body, string_match("predict"))
    expected_message = RegexMessageTest.from_node(_EQUIVALENT_PREPROCESSING_ID_PATTERN, prediction.value)
    assert_adds_messages_strict(test_case, expected_message)


def _pipeline_source(
    *,
    train_steps: str,
    test_steps: str,
    columns: str = '["x1", "x2"]',
    fit_steps: str = "model.fit(Xtrain, ytrain)",
    prediction: str = "model.predict(Xtest)",
    name: str = "",
) -> str:
    source = dedent(f"""
        # Test case: {name}

        import numpy
        import pandas
        import sklearn.ensemble
        import sklearn.impute
        import sklearn.model_selection
        import sklearn.preprocessing

        data = pandas.read_csv("data.csv")
        labels = pandas.read_csv("labels.csv")
        X = data[{columns}]
        y = labels["y"]
        Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
            X, y, train_size=0.8, random_state=42
        )
        __TRAIN_STEPS__
        model = sklearn.ensemble.RandomForestClassifier(random_state=42)
        __FIT_STEPS__
        __TEST_STEPS__
        predictions = {prediction}
        """)
    # NOTE: Don't replace these placeholders with f-strings. This will mess up the dedent operation.
    source = source.replace("__TRAIN_STEPS__", train_steps)
    source = source.replace("__FIT_STEPS__", fit_steps)
    source = source.replace("__TEST_STEPS__", test_steps)
    return source
