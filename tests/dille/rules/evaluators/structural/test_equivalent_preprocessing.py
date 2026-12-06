from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

_EQUIVALENT_PREPROCESSING_ID = "RFC-0202"
_EQUIVALENT_PREPROCESSING_ID_PATTERN = f"{_EQUIVALENT_PREPROCESSING_ID}-.*"


class TestEquivalentPreprocessing(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_EQUIVALENT_PREPROCESSING_ID]

    def test_allows_csv_split_train_and_test_prediction(self) -> None:
        source = _pipeline_source(train_steps="", test_steps="")
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_allows_stateful_fit_transform_on_all_columns(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                scaler = sklearn.preprocessing.StandardScaler()
                Xtrain = scaler.fit_transform(Xtrain)
                """),
            test_steps="Xtest = scaler.transform(Xtest)",
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_allows_stateful_fit_then_transform_on_all_columns(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                scaler = sklearn.preprocessing.StandardScaler()
                scaler.fit(Xtrain)
                Xtrain = scaler.transform(Xtrain)
                """),
            test_steps="Xtest = scaler.transform(Xtest)",
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_unequal_stateful_transformations(self) -> None:
        cases = [
            (
                "missing-test-transform",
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
                "fit-test-data",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    Xtrain = scaler.fit_transform(Xtrain)
                    """),
                "Xtest = scaler.fit_transform(Xtest)",
            ),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            expected_message = _expected_prediction_message(self, source)
            assert_adds_messages(self, expected_message)

    def test_allows_stateful_fit_transform_on_selected_columns(self) -> None:
        cases = [
            (
                "unnamed-columns",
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
                "equal-named-columns",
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
                "equivalent-named-columns",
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
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            self.walk_script(source)

            assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_unequal_stateful_transformations_on_selected_columns(self) -> None:
        cases = [
            (
                "missing-train-transform",
                "scaler = sklearn.preprocessing.StandardScaler()",
                dedent("""
                    tmp_Xtext_x1 = Xtest[['x1']]
                    Xtest = scaler.transform(tmp_Xtext_x1)
                """),
            ),
            (
                "missing-test-transform",
                dedent("""
                    scaler = sklearn.preprocessing.StandardScaler()
                    tmp_Xtrain_x1 = Xtrain[['x1']]
                    Xtrain = scaler.fit_transform(tmp_Xtrain_x1)
                """),
                "",
            ),
            (
                "fit-test-data",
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
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            expected_message = _expected_prediction_message(self, source)
            assert_adds_messages(self, expected_message)

    def test_allows_equivalent_non_stateful_transformations(self) -> None:
        cases = [
            ("equivalent-without-parameters", "Xtrain = numpy.log(Xtrain)", "Xtest = numpy.log(Xtest)"),
            ("equivalent-with-parameters", "Xtrain = numpy.power(Xtrain, 10)", "Xtest = numpy.power(Xtest, 10)"),
        ]

        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            self.walk_script(source)

            assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_unequal_non_stateful_transformations(self) -> None:
        cases = [
            ("missing-test-transformation", "Xtrain = numpy.log(Xtrain)", ""),
            ("missing-train-transformation", "", "Xtest = numpy.log(Xtest)"),
            ("different-arguments", "Xtrain = numpy.power(Xtrain, 2)", "Xtest = numpy.power(Xtest, 10)"),
        ]
        for name, train_steps, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            expected_message = _expected_prediction_message(self, source)
            assert_adds_messages(self, expected_message)

    def test_allows_same_selected_columns(self) -> None:
        source = _pipeline_source(
            train_steps='Xtrain = Xtrain[["x1"]]',
            test_steps='Xtest = Xtest[["x1"]]',
            columns='["x1", "x2", "x3"]',
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_different_selected_columns(self) -> None:
        cases = [
            ("no-overlap", "['x1']", "['x2']"),
            ("partial-overlap", "['x1', 'x2']", "['x2', 'x3']"),
            ("train-subset", "['x1']", "['x1', 'x2']"),
            ("test-subset", "['x1', 'x2']", "['x1']"),
        ]
        for name, train_columns, test_columns in cases:
            source = _pipeline_source(
                train_steps=f"Xtrain = Xtrain[{train_columns}]",
                test_steps=f"Xtest = Xtest[{test_columns}]",
                columns='["x1", "x2", "x3"]',
                name=name,
            )
            expected_message = _expected_prediction_message(self, source)
            assert_adds_messages(self, expected_message)

    def test_allows_equivalent_multi_step_transformations(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                first = sklearn.preprocessing.StandardScaler()
                Xtrain = first.fit_transform(Xtrain)
                second = sklearn.preprocessing.StandardScaler()
                Xtrain = second.fit_transform(Xtrain)
                """),
            test_steps=dedent("""
                Xtest = first.transform(Xtest)
                Xtest = second.transform(Xtest)
                """),
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_different_multi_step_transformations(self) -> None:
        train_steps = dedent("""
            first = sklearn.impute.SimpleImputer(strategy='median')
            Xtrain = first.fit_transform(Xtrain)
            second = sklearn.preprocessing.StandardScaler()
            Xtrain = second.fit_transform(Xtrain)
            """)
        cases = [
            (
                "same-first-different-second",
                dedent("""
                    Xtest = first.transform(Xtest)
                    Xtest = second.fit_transform(Xtest)
                    """),
            ),
            (
                "different-first-same-second",
                dedent("""
                    Xtest = first.fit_transform(Xtest)
                    Xtest = second.transform(Xtest)
                    """),
            ),
            (
                "same-first-missing-second",
                "Xtest = first.transform(Xtest)",
            ),
            (
                "same-second-missing-first",
                "Xtest = second.transform(Xtest)",
            ),
            (
                "same-first-different-transform-second",
                dedent("""
                    second_2 = sklearn.preprocessing.StandardScaler()
                    Xtest = first.transform(Xtest)
                    second_2.fit(Xtest)
                    Xtest = second_2.transform(Xtest)
                    """),
            ),
            (
                "different-first-transform-same-second",
                dedent("""
                    first_2 = sklearn.impute.SimpleImputer(strategy='median')
                    first_2.fit(Xtest)
                    Xtest = first_2.transform(Xtest)
                    Xtest = second.transform(Xtest)
                    """),
            ),
        ]
        for name, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, name=name)
            expected_message = _expected_prediction_message(self, source)
            assert_adds_messages(self, expected_message)

    def test_reports_unequal_middle_step_in_three_step_pipeline(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                first = sklearn.impute.SimpleImputer(strategy='median')
                Xtrain = first.fit_transform(Xtrain)
                second = sklearn.preprocessing.StandardScaler()
                Xtrain = second.fit_transform(Xtrain)
                third = sklearn.preprocessing.Binarizer(threshold=0)
                Xtrain = third.fit_transform(Xtrain)
                """),
            test_steps=dedent("""
                Xtest = first.transform(Xtest)
                Xtest = second.fit_transform(Xtest)
                Xtest = third.transform(Xtest)
                """),
        )
        expected_message = _expected_prediction_message(self, source)

        assert_adds_messages(self, expected_message)

    def test_allows_equivalent_transformations_on_two_columns(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                first = sklearn.preprocessing.StandardScaler()
                tmp_Xtrain_x1 = Xtrain[['x1']]
                tmp_Xtrain_x2 = Xtrain[['x2']]
                Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
                second = sklearn.preprocessing.StandardScaler()
                Xtrain[['x2']] = second.fit_transform(tmp_Xtrain_x2)
                """),
            test_steps=dedent("""
                tmp_Xtest_x1 = Xtest[['x1']]
                tmp_Xtest_x2 = Xtest[['x2']]
                Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                """),
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_unequal_transformation_on_one_of_two_columns(self) -> None:
        train_steps = dedent("""
            first = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x1 = Xtrain[['x1']]
            Xtrain[['x1']] = first.fit_transform(tmp_Xtrain_x1)
            second = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x2 = Xtrain[['x2']]
            Xtrain[['x2']] = second.fit_transform(tmp_Xtrain_x2)
            """)
        cases = [
            (
                "same-first-missing-second",
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                """),
            ),
            (
                "missing-first-same-second",
                dedent("""
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                """),
            ),
            (
                "same-first-different-second",
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.transform(tmp_Xtest_x1)
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.fit_transform(tmp_Xtest_x2)
                    """),
            ),
            (
                "different-first-same-second",
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = first.fit_transform(tmp_Xtest_x1)
                    tmp_Xtest_x2 = Xtest[['x2']]
                    Xtest[['x2']] = second.transform(tmp_Xtest_x2)
                    """),
            ),
        ]

        for name, test_steps in cases:
            source = _pipeline_source(name=name, train_steps=train_steps, test_steps=test_steps)
            expected_message = _expected_prediction_message(self, source)

            assert_adds_messages(self, expected_message)

    def test_reports_missing_test_transform_with_aliased_data(self) -> None:
        train_steps = dedent("""
            scaler = sklearn.preprocessing.StandardScaler()
            Xtrain = scaler.fit_transform(Xtrain)
            """)
        cases = [
            ("self-assigned-test-data", "", "Xtest = Xtest", "Xtrain", "Xtest"),
            # Also the canonical form of a loop over the test data, which unrolls to `_dil_wdl_data_0 = Xtest`.
            ("aliased-test-data", "", "Xeval = Xtest", "Xtrain", "Xeval"),
            ("alias-chain-test-data", "", "Xeval = Xtest\nXfinal = Xeval", "Xtrain", "Xfinal"),
            ("aliased-test-data-before-transform", "", "Xeval = Xtest\nXtest = scaler.transform(Xtest)", "Xtrain", "Xeval"),
            ("self-assigned-train-data", "Xtrain = Xtrain", "", "Xtrain", "Xtest"),
            ("aliased-train-data", "Xfit = Xtrain", "", "Xfit", "Xtest"),
            ("tuple-aliased-data", "Xfit, Xeval = Xtrain, Xtest", "", "Xfit", "Xeval"),
            ("aliased-tuple-alias", "Xfit, Xeval = Xtrain, Xtest", "Xfinal = Xeval", "Xfit", "Xfinal"),
        ]
        for name, train_alias, test_steps, fit_data, predict_data in cases:
            source = _pipeline_source(
                train_steps=train_steps + train_alias,
                test_steps=test_steps,
                fit_data=fit_data,
                predict_data=predict_data,
                name=name,
            )
            expected_message = _expected_prediction_message(self, source)

            assert_adds_messages_strict(self, expected_message)

    def test_allows_equal_transforms_with_aliased_data(self) -> None:
        train_steps = dedent("""
            scaler = sklearn.preprocessing.StandardScaler()
            Xtrain = scaler.fit_transform(Xtrain)
            """)
        cases = [
            ("self-assigned-test-data", "", "Xtest = Xtest", "Xtrain", "Xtest"),
            ("aliased-test-data", "", "Xeval = Xtest", "Xtrain", "Xeval"),
            ("alias-chain-test-data", "", "Xeval = Xtest\nXfinal = Xeval", "Xtrain", "Xfinal"),
            ("self-assigned-train-data", "Xtrain = Xtrain", "", "Xtrain", "Xtest"),
            ("aliased-train-data", "Xfit = Xtrain", "", "Xfit", "Xtest"),
            ("tuple-aliased-data", "", "Xfit, Xeval = Xtrain, Xtest", "Xtrain", "Xeval"),
            ("aliased-tuple-alias", "", "Xfit, Xeval = Xtrain, Xtest\nXfinal = Xeval", "Xtrain", "Xfinal"),
        ]
        for name, train_alias, test_alias, fit_data, predict_data in cases:
            source = _pipeline_source(
                train_steps=train_steps + train_alias,
                test_steps="Xtest = scaler.transform(Xtest)\n" + test_alias,
                fit_data=fit_data,
                predict_data=predict_data,
                name=name,
            )
            self.walk_script(source)

            assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_allows_equal_transforms_on_selected_columns_with_aliased_data(self) -> None:
        source = _pipeline_source(
            train_steps=dedent("""
                scaler = sklearn.preprocessing.StandardScaler()
                tmp_Xtrain_x1 = Xtrain[['x1']]
                Xtrain[['x1']] = scaler.fit_transform(tmp_Xtrain_x1)
                """),
            test_steps=dedent("""
                tmp_Xtest_x1 = Xtest[['x1']]
                Xtest[['x1']] = scaler.transform(tmp_Xtest_x1)
                Xeval = Xtest
                """),
            predict_data="Xeval",
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_unequal_transforms_on_selected_columns_with_aliased_data(self) -> None:
        train_steps = dedent("""
            scaler = sklearn.preprocessing.StandardScaler()
            tmp_Xtrain_x1 = Xtrain[['x1']]
            Xtrain[['x1']] = scaler.fit_transform(tmp_Xtrain_x1)
            """)
        cases = [
            ("missing-test-transform", "Xeval = Xtest"),
            (
                "fit-test-data",
                dedent("""
                    tmp_Xtest_x1 = Xtest[['x1']]
                    Xtest[['x1']] = scaler.fit_transform(tmp_Xtest_x1)
                    Xeval = Xtest
                    """),
            ),
        ]
        for name, test_steps in cases:
            source = _pipeline_source(train_steps=train_steps, test_steps=test_steps, predict_data="Xeval", name=name)
            expected_message = _expected_prediction_message(self, source)

            assert_adds_messages_strict(self, expected_message)

    def test_allows_equal_transforms_in_inlined_function(self) -> None:
        # The canonical form of `def scale(data): return scaler.transform(data)`, called on the train and the test data:
        # inlining binds the argument and the return value of each call to a new name.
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
        )
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _EQUIVALENT_PREPROCESSING_ID_PATTERN)

    def test_reports_missing_test_transform_in_inlined_function(self) -> None:
        # The canonical form of `def scale(data): return scaler.transform(data)`, only called on the train data.
        source = _pipeline_source(
            train_steps=dedent("""
                scaler = sklearn.preprocessing.StandardScaler()
                _fit_result = scaler.fit(Xtrain)
                data_0 = Xtrain
                return_0 = scaler.transform(data_0)
                Xtrain = return_0
                """),
            test_steps="",
        )
        expected_message = _expected_prediction_message(self, source)

        assert_adds_messages_strict(self, expected_message)


def _pipeline_source(
    *,
    train_steps: str,
    test_steps: str,
    columns: str = '["x1", "x2"]',
    fit_data: str = "Xtrain",
    predict_data: str = "Xtest",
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
        model.fit({fit_data}, ytrain)
        __TEST_STEPS__
        predictions = model.predict({predict_data})
        """)
    # NOTE: Don't replace these placeholders with f-strings. This will mess up the dedent operation.
    source = source.replace("__TRAIN_STEPS__", train_steps)
    source = source.replace("__TEST_STEPS__", test_steps)
    return source


def _expected_prediction_message(test_case: DilleCheckerTestCase, source: str) -> RegexMessageTest:
    ast = test_case.walk_script(source)
    prediction = find_node(ast.body, string_match("predict"))
    expected_message = RegexMessageTest.from_node(_EQUIVALENT_PREPROCESSING_ID_PATTERN, prediction.value)
    return expected_message
