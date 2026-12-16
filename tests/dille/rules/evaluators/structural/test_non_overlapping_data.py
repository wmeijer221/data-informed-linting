from textwrap import dedent

import pytest

from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluators.sklearn_endpoint_sets import CROSS_VALIDATION_SPLITTER_ENDPOINTS
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages_strict, assert_not_adds_messages_with_pattern

_NON_OVERLAPPING_DATA_ID = "RFC-0203"
_NON_OVERLAPPING_DATA_ID_PATTERN = f"{_NON_OVERLAPPING_DATA_ID}-.*"

# Per wrapper: the prefix of its non-overlapping data rule, and its constructor around `<estimator>`.
_ESTIMATOR = "<estimator>"
_WRAPPER_CONSTRUCTORS = dict(
    GCV=f"sklearn.model_selection.GridSearchCV({_ESTIMATOR}, param_grid)",
    RSC=f"sklearn.model_selection.RandomizedSearchCV({_ESTIMATOR}, param_grid)",
    TTC=f"sklearn.model_selection.TunedThresholdClassifierCV({_ESTIMATOR})",
    CCV=f"sklearn.calibration.CalibratedClassifierCV({_ESTIMATOR})",
    RFE=f"sklearn.feature_selection.RFE({_ESTIMATOR})",
    RFECV=f"sklearn.feature_selection.RFECV({_ESTIMATOR})",
)
_WRAPPER_RULE_PATTERN = r"(GCV|RSC|TTC|CCV|RFE|RFECV)-0203-.*"
# The statements that construct the cross-validation splitter that the manual cross-validation loops iterate over.
_KFOLD_SPLITTER = """
_n_splits = 5
splitter = sklearn.model_selection.KFold(n_splits=_n_splits)
"""
# Per data that is split off first (validation, training, or test data): the outputs of the first split of `X` and `y`,
# the outputs of the first split that the second split splits, and the outputs of the second split.
_NESTED_SPLIT_OUTPUTS = dict(
    validation=("Xtraintest, Xval, ytraintest, yval", "Xtraintest, ytraintest", "Xtrain, Xtest, ytrain, ytest"),
    training=("Xtrain, Xtestval, ytrain, ytestval", "Xtestval, ytestval", "Xtest, Xval, ytest, yval"),
    test=("Xtrainval, Xtest, ytrainval, ytest", "Xtrainval, ytrainval", "Xtrain, Xval, ytrain, yval"),
)


class _NonOverlappingDataTestCase(DilleCheckerTestCase):
    """Shared setup of the S2 test classes. It has no tests, and isn't collected, as its name doesn't start with `Test`."""

    RUN_SAFE = False
    TARGET_RULES = [_NON_OVERLAPPING_DATA_ID]

    def _assert_reports_predict(self, source: str) -> None:
        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages_strict(self, expected)

    def _assert_allows(self, source: str) -> None:
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)


class TestNonOverlappingData(_NonOverlappingDataTestCase):
    """The basic cases: training and test data that come from one `train_test_split` call."""

    def test_allows_data_split_with_one_train_test_split_call(self) -> None:
        source = _source(body="""
            _train_size = 0.8
            _seed = 42
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
                X, y, train_size=_train_size, random_state=_seed
            )
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_test_data_taken_from_the_training_output_of_a_split(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtest = Xtrain[:50]
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataFromSeparateOrigins(_NonOverlappingDataTestCase):
    """
    Data from origins that only one side uses, such as separately loaded files, which are assumed to be disjoint. A file
    that is loaded twice is one origin. The rule identifies files by their path and doesn't read them, so the paths in
    these tests don't exist.
    """

    def test_allows_training_and_test_data_from_different_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            _train_path = "train.csv"
            train = pandas.read_csv(_train_path)
            _test_path = "test.csv"
            test = pandas.read_csv(_test_path)
            _label_column = "y"
            Xtrain = train.drop(columns=_label_column)
            ytrain = train["y"]
            Xtest = test.drop(columns=_label_column)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_rows_of_the_same_file_loaded_twice(self) -> None:
        source = _source_loading_the_same_file_twice(second_load="same_features = pandas.read_csv(_path)")

        self._assert_reports_predict(source)

    def test_reports_rows_of_the_same_file_loaded_twice_in_other_ways(self) -> None:
        # Per case: how the file is loaded the second time. The same path in another name, or other options of the loader
        # (e.g., another separator), still read the same rows.
        second_loads = dict(
            path_in_another_name="""
                _same_path = "features.csv"
                same_features = pandas.read_csv(_same_path)
                """,
            other_options="""
                _separator = ","
                same_features = pandas.read_csv(_path, sep=_separator)
                """,
        )
        for second_load in second_loads.values():
            source = _source_loading_the_same_file_twice(second_load=dedent(second_load))

            self._assert_reports_predict(source)


class TestNonOverlappingDataInSubscripts(_NonOverlappingDataTestCase):
    """
    Rows that subscripts select from the same data (e.g., `X[100:]` and `X[:100]`). They aren't random samples of the
    data, so they're reported whether or not the selected rows overlap.
    """

    def test_reports_rows_selected_by_subscripts(self) -> None:
        # Per case: the rows of the training data, and the rows of the test data.
        cases = dict(
            clearly_overlapping=(":150", "50:"),
            barely_overlapping=(":101", "100:"),
            non_overlapping=("100:", ":100"),
        )
        for training_rows, test_rows in cases.values():
            source = _source(body=f"""
                Xtrain = X[{training_rows}]
                ytrain = y[{training_rows}]
                Xtest = X[{test_rows}]
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """)

            self._assert_reports_predict(source)


class TestNonOverlappingDataInSampledData(_NonOverlappingDataTestCase):
    """
    Rows that are sampled from the same data by other means than a random split, such as `DataFrame.sample` or
    resampling. Overlapping or not, the samples aren't separated by a random split, so they're reported.
    """

    def test_reports_samples_of_the_same_data(self) -> None:
        # Per case: how the test data is sampled after the training data.
        test_samples = dict(
            # With the same seed, the smaller sample holds the first rows of the larger one, so they overlap entirely.
            overlapping_sample="""
                _test_fraction = 0.2
                Xtest = X.sample(frac=_test_fraction, random_state=_seed)
                """,
            rows_left_out_of_the_training_sample="""
                _train_index = Xtrain.index
                Xtest = X.drop(index=_train_index)
                """,
        )
        training_sample = dedent("""
            _train_fraction = 0.8
            _seed = 42
            Xtrain = X.sample(frac=_train_fraction, random_state=_seed)
            ytrain = y.sample(frac=_train_fraction, random_state=_seed)
            """)
        evaluation = dedent("""
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)
        for test_sample in test_samples.values():
            source = _source(body=training_sample + dedent(test_sample) + evaluation)

            self._assert_reports_predict(source)

    def test_reports_resampling_with_replacement(self) -> None:
        # Resampled data has the same origin, and isn't separated by a random split. Whether a bootstrap may be evaluated
        # on its out-of-bag rows is still open (#138).
        source = _source(body="""
            import sklearn.utils

            _replace = True
            _seed = 42
            _other_seed = 7
            Xtrain, ytrain = sklearn.utils.resample(X, y, replace=_replace, random_state=_seed)
            Xtest, ytest = sklearn.utils.resample(X, y, replace=_replace, random_state=_other_seed)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataInConcatenatedData(_NonOverlappingDataTestCase):
    """Training or test data that is concatenated from several parts."""

    def test_allows_test_data_concatenated_from_test_outputs_only(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _head = Xtest[:10]
            _parts = [Xtest, _head]
            Xtest = pandas.concat(_parts)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_allows_test_data_concatenated_with_itself(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _parts = [Xtest, Xtest]
            Xtest = pandas.concat(_parts)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_allows_training_data_concatenated_from_split_outputs_other_than_the_evaluated_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=_seed)
            _features = [Xtrain, Xtest]
            Xtrain = pandas.concat(_features)
            _labels = [ytrain, ytest]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
            """)

        self._assert_allows(source)

    def test_reports_test_rows_concatenated_into_training_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _features = [Xtrain, Xtest]
            Xtrain = pandas.concat(_features)
            _labels = [ytrain, ytest]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_a_subset_of_the_test_rows_concatenated_into_training_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _feature_head = Xtest[:10]
            _features = [Xtrain, _feature_head]
            Xtrain = pandas.concat(_features)
            _label_head = ytest[:10]
            _labels = [ytrain, _label_head]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_training_rows_concatenated_into_a_separately_loaded_test_set(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            _train_path = "train.csv"
            train = pandas.read_csv(_train_path)
            _new_path = "new.csv"
            new = pandas.read_csv(_new_path)
            _label_column = "y"
            X = train.drop(columns=_label_column)
            y = train["y"]
            Xnew = new.drop(columns=_label_column)
            _head_size = 100
            _head = X.head(_head_size)
            _parts = [Xnew, _head]
            Xtest = pandas.concat(_parts)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(X, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataOnDataContainingTheTrainingData(_NonOverlappingDataTestCase):
    """
    Test data that equals or contains the training data is missing validation, which S6 (RFC-0207) reports. S2 allows
    it, so that the two rules don't overlap.
    """

    def test_allows_test_data_that_equals_the_training_data(self) -> None:
        bodies = dict(
            unsplit_data="""
                _result = model.fit(X, y)
                predictions = model.predict(X)
                """,
            training_output_of_a_split="""
                _seed = 42
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtrain)
                """,
            # Preprocessing binds names to other names itself, e.g., when it unrolls a loop over data or inlines a
            # function, so the same data is recognized under another name.
            another_name_of_the_training_data="""
                _seed = 42
                Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                Xtest = Xtrain
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """,
        )
        for body in bodies.values():
            source = _source(body=body)

            self._assert_allows(source)

    def test_allows_test_data_that_contains_the_training_data(self) -> None:
        bodies = dict(
            input_of_a_split="""
                _seed = 0
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(X)
                """,
            data_that_training_rows_are_selected_from="""
                Xtrain = X[100:]
                ytrain = y[100:]
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(X)
                """,
            concatenation_of_the_split_outputs="""
                _seed = 0
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                _parts = [Xtrain, Xtest]
                Xall = pandas.concat(_parts)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xall)
                """,
        )
        for body in bodies.values():
            source = _source(body=body)

            self._assert_allows(source)


class TestNonOverlappingDataInSeparateSplits(_NonOverlappingDataTestCase):
    """Training and test data that come from separate `train_test_split` calls."""

    def test_reports_data_from_separate_splits_with_the_same_seed(self) -> None:
        # The two calls split the data in the same way, so these outputs happen to be disjoint. Each call is still a split
        # of its own: that the outputs are disjoint depends on the calls being kept identical.
        source = _source(body="""
            _train_size = 0.8
            _seed = 42
            Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, train_size=_train_size, random_state=_seed)
            _, Xtest, _, ytest = sklearn.model_selection.train_test_split(X, y, train_size=_train_size, random_state=_seed)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_data_from_separate_splits_with_different_or_no_seeds(self) -> None:
        # Per case: the arguments of the first split, and the arguments of the second split.
        cases = dict(
            different_seeds=("train_size=_train_size, random_state=_seed", "train_size=_train_size, random_state=_other_seed"),
            no_seeds=("train_size=_train_size", "train_size=_train_size"),
        )
        for first_arguments, second_arguments in cases.values():
            source = _source(body=f"""
                _train_size = 0.8
                _seed = 42
                _other_seed = 7
                Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, {first_arguments})
                _, Xtest, _, ytest = sklearn.model_selection.train_test_split(X, y, {second_arguments})
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """)

            self._assert_reports_predict(source)

    def test_allows_separate_splits_without_seeds_of_different_files(self) -> None:
        # The splits split different files, which are separate origins. Had both files been loaded from the same path,
        # they would be the same origin, and the separate splits would be reported like the ones above.
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            _first_path = "first.csv"
            first = pandas.read_csv(_first_path)
            _second_path = "second.csv"
            second = pandas.read_csv(_second_path)
            _label_column = "y"
            X = first.drop(columns=_label_column)
            y = first["y"]
            Xother = second.drop(columns=_label_column)
            yother = second["y"]
            _train_size = 0.8
            Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, train_size=_train_size)
            _, Xtest, _, ytest = sklearn.model_selection.train_test_split(Xother, yother, train_size=_train_size)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)


class TestNonOverlappingDataInNestedSplits(_NonOverlappingDataTestCase):
    """
    Data that is split twice: the first split separates one of the training, test, and validation data from the other
    two, and the second split separates those two. Each test covers all three choices of the first split.
    """

    def test_allows_evaluation_on_validation_data_after_test_data(self) -> None:
        evaluation = """
            _result = model.fit(Xtrain, ytrain)
            test_predictions = model.predict(Xtest)
            validation_predictions = model.predict(Xval)
            """
        for splits in _nested_splits(unshuffled_split=None).values():
            source = _source(body=splits + dedent(evaluation))

            self._assert_allows(source)

    def test_allows_evaluation_on_data_that_the_training_data_is_split_from(self) -> None:
        # S2 allows this because the evaluated data contains the training data: that's missing validation, which S6
        # (RFC-0207) reports. S2 uses S6's check for it, so that the two rules never report the same call (see
        # `TestNonOverlappingDataOnDataContainingTheTrainingData`).
        # Per data that is split off first: training on an output of the second split, and evaluating on its input. When
        # the training data is split off first, the second split only separates the test and validation data.
        evaluations = dict(
            validation="""
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtraintest)
                """,
            training="""
                _result = model.fit(Xtest, ytest)
                predictions = model.predict(Xtestval)
                """,
            test="""
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtrainval)
                """,
        )
        nested_splits = _nested_splits(unshuffled_split=None)
        for split_off_first, evaluation in evaluations.items():
            source = _source(body=nested_splits[split_off_first] + dedent(evaluation))

            self._assert_allows(source)

    def test_reports_evaluation_on_data_that_is_split_from_the_training_data(self) -> None:
        # Per data that is split off first: training on the input of the second split, and evaluating on an output of it.
        evaluations = dict(
            validation="""
                _result = model.fit(Xtraintest, ytraintest)
                predictions = model.predict(Xtest)
                """,
            training="""
                _result = model.fit(Xtestval, ytestval)
                predictions = model.predict(Xval)
                """,
            test="""
                _result = model.fit(Xtrainval, ytrainval)
                predictions = model.predict(Xval)
                """,
        )
        nested_splits = _nested_splits(unshuffled_split=None)
        for split_off_first, evaluation in evaluations.items():
            source = _source(body=nested_splits[split_off_first] + dedent(evaluation))

            self._assert_reports_predict(source)


class TestNonOverlappingDataInUnshuffledSplits(_NonOverlappingDataTestCase):
    """
    `train_test_split(..., shuffle=False)` isn't random, so it doesn't separate the data. In nested splits, only the
    split that separates the training data from the evaluated data has to shuffle.
    """

    def test_allows_data_from_a_split_that_shuffles_explicitly(self) -> None:
        source = _source(body="""
            _shuffle = True
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=_shuffle)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_data_from_a_split_without_shuffling(self) -> None:
        source = _source(body="""
            _shuffle = False
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=_shuffle)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_raises_for_a_split_that_may_not_shuffle(self) -> None:
        source = _source(body="""
            import config

            _shuffle = config.shuffle
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=_shuffle)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        with pytest.raises(DilleException):
            self.walk_script(source)

    def test_reports_nested_splits_without_shuffling_between_the_training_and_the_evaluated_data(self) -> None:
        # Per data that is split off first: the split that separates the training data from the evaluated data, which
        # doesn't shuffle, and the evaluated data.
        cases = dict(
            validation=("second", "Xtest"),
            training=("first", "Xtest"),
            test=("second", "Xval"),
        )
        for split_off_first, (unshuffled_split, evaluated_data) in cases.items():
            splits = _nested_splits(unshuffled_split=unshuffled_split)[split_off_first]
            source = _source(body=splits + _fit_and_predict(evaluated_data=evaluated_data))

            self._assert_reports_predict(source)

    def test_allows_nested_splits_without_shuffling_between_other_data(self) -> None:
        # Per data that is split off first: the split that doesn't shuffle, which doesn't separate the training data from
        # the evaluated data, and the evaluated data.
        cases = dict(
            validation=("first", "Xtest"),
            training=("second", "Xtest"),
            test=("first", "Xval"),
        )
        for split_off_first, (unshuffled_split, evaluated_data) in cases.items():
            splits = _nested_splits(unshuffled_split=unshuffled_split)[split_off_first]
            source = _source(body=splits + _fit_and_predict(evaluated_data=evaluated_data))

            self._assert_allows(source)


class TestNonOverlappingDataInManualCrossValidation(_NonOverlappingDataTestCase):
    """
    The training and test folds of a cross-validation splitter that is iterated in a loop around the evaluation.
    Preprocessing doesn't unroll these loops, so it assigns each fold to a name inside the loop.
    """

    def test_allows_folds_of_every_cross_validation_splitter(self) -> None:
        constructions = _splitter_constructions()
        loops = [constructions[name] + dedent(f"""
                for train_indices, test_indices in splitter_{name}.split(X, y, groups):
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = X.iloc[test_indices]
                    predictions = model.predict(Xtest)
                """) for name in constructions]
        # Splitters that split by groups (e.g., `GroupKFold`) or by label (e.g., `StratifiedKFold`) need these
        # arguments; the others ignore them.
        groups = 'groups = X["group"]\n'
        source = _source(body=groups + "\n".join(loops))

        self._assert_allows(source)

    def test_allows_folds_in_other_loop_shapes(self) -> None:
        """
        Loop variables aren't traced, so S2 recognizes folds with logic of its own: it walks up from a subscript (e.g.,
        `X.iloc[train_indices]`) to an enclosing loop over the folds of a splitter, and matches the subscript's index by
        name to the indices that the loop yields. Each case is another shape in which preprocessing leaves such a loop
        and its folds, and that this logic has to handle.
        """
        loops = dict(
            # The loop iterates over a name, which S2 resolves to the `split` call that it is assigned.
            named_split_iterator="""
                splits = splitter.split(X)
                for train_indices, test_indices in splits:
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = X.iloc[test_indices]
                    predictions = model.predict(Xtest)
                """,
            # `enumerate` yields pairs of a number and the indices, so the indices are nested in the loop's target.
            numbered_folds="""
                for fold, (train_indices, test_indices) in enumerate(splitter.split(X)):
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = X.iloc[test_indices]
                    predictions = model.predict(Xtest)
                """,
            # Preprocessing leaves the loop's iterable as written, so `enumerate` keeps the number it starts at.
            folds_numbered_from_one="""
                for fold, (train_indices, test_indices) in enumerate(splitter.split(X), 1):
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = X.iloc[test_indices]
                    predictions = model.predict(Xtest)
                """,
            # Preprocessing leaves tuple assignments as written, so each fold is an element of a tuple.
            folds_assigned_together="""
                for train_indices, test_indices in splitter.split(X):
                    Xtrain, Xtest = X.iloc[train_indices], X.iloc[test_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    predictions = model.predict(Xtest)
                """,
            # Fold indices are positions, so they separate the rows of any data that both folds are selected from, such
            # as a NumPy copy of the data that the splitter splits.
            folds_selected_from_a_copy_of_the_split_data="""
                Xvalues = X.to_numpy()
                yvalues = y.to_numpy()
                for train_indices, test_indices in splitter.split(X):
                    Xtrain = Xvalues[train_indices]
                    ytrain = yvalues[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = Xvalues[test_indices]
                    predictions = model.predict(Xtest)
                """,
        )
        for loop in loops.values():
            source = _source(body=_KFOLD_SPLITTER + dedent(loop))

            self._assert_allows(source)

    def test_allows_evaluation_on_data_that_contains_the_training_fold(self) -> None:
        # Like in `TestNonOverlappingDataOnDataContainingTheTrainingData`, this is missing validation, which S6 reports.
        evaluations = dict(
            full_data="predictions = model.predict(X)",
            training_fold="predictions = model.predict(Xtrain)",
        )
        for evaluation in evaluations.values():
            loop = f"""
                for train_indices, test_indices in splitter.split(X):
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    {evaluation}
                """
            source = _source(body=_KFOLD_SPLITTER + dedent(loop))

            self._assert_allows(source)

    def test_reports_folds_selected_from_different_data(self) -> None:
        # The rows of `X` are in another order in `Xshuffled`, so the same positions select other rows.
        source = _source(body=_KFOLD_SPLITTER + dedent("""
            _fraction = 1
            Xshuffled = X.sample(frac=_fraction)
            for train_indices, test_indices in splitter.split(X):
                Xtrain = Xshuffled.iloc[train_indices]
                ytrain = y.iloc[train_indices]
                _result = model.fit(Xtrain, ytrain)
                Xtest = X.iloc[test_indices]
                predictions = model.predict(Xtest)
            """))

        self._assert_reports_predict(source)

    def test_reports_indices_that_a_non_splitter_loop_yields(self) -> None:
        # The pairs aren't a literal, as preprocessing unrolls loops over literals.
        source = _source(body="""
            index_pairs = zip(train_index_sets, test_index_sets)
            for train_indices, test_indices in index_pairs:
                Xtrain = X.iloc[train_indices]
                ytrain = y.iloc[train_indices]
                _result = model.fit(Xtrain, ytrain)
                Xtest = X.iloc[test_indices]
                predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataThroughFittedEstimators(_NonOverlappingDataTestCase):
    """
    Data that an estimator's method returns (e.g., `scaler.transform(Xtest)`) holds the rows of its arguments. The
    estimator that the method is called on passes no rows between the two sides, whatever it was fitted on.
    """

    def test_allows_split_data_transformed_by_a_fitted_estimator(self) -> None:
        bodies = dict(
            fitted_while_transforming_the_training_data="""
                import sklearn.preprocessing

                _seed = 42
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                scaler = sklearn.preprocessing.StandardScaler()
                Xtrain = scaler.fit_transform(Xtrain)
                Xtest = scaler.transform(Xtest)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """,
            fitted_separately="""
                import sklearn.preprocessing

                _seed = 42
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                scaler = sklearn.preprocessing.StandardScaler()
                _fitted = scaler.fit(Xtrain)
                Xtrain = scaler.transform(Xtrain)
                Xtest = scaler.transform(Xtest)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """,
            transforming_columns="""
                import sklearn.preprocessing

                _seed = 42
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                scaler = sklearn.preprocessing.StandardScaler()
                _train_columns = Xtrain[['x1']]
                Xtrain[['x1']] = scaler.fit_transform(_train_columns)
                _test_columns = Xtest[['x1']]
                Xtest[['x1']] = scaler.transform(_test_columns)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """,
            # Fitting on the data before the split leaks what the scaler learns into the training data, but no rows.
            fitted_on_the_data_before_the_split="""
                import sklearn.preprocessing

                scaler = sklearn.preprocessing.StandardScaler()
                _fitted = scaler.fit(X)
                _seed = 42
                Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                Xtrain = scaler.transform(Xtrain)
                Xtest = scaler.transform(Xtest)
                _result = model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """,
        )
        for body in bodies.values():
            source = _source(body=body)

            self._assert_allows(source)

    def test_reports_training_rows_transformed_into_the_test_data(self) -> None:
        source = _source(body="""
            import sklearn.preprocessing

            _seed = 0
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtest = Xtrain[:50]
            scaler = sklearn.preprocessing.StandardScaler()
            Xtrain = scaler.fit_transform(Xtrain)
            Xtest = scaler.transform(Xtest)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataAlongsideModelSelection(_NonOverlappingDataTestCase):
    """
    Model selection elsewhere in the module, before or after the evaluated call, doesn't change the data of that call.
    S2 used to look for cross-validation of the estimator anywhere in the module. It then failed on model selection
    after the evaluated call, whose names weren't traced yet, and reported nothing (#118).
    """

    def test_reports_non_random_split_alongside_model_selection(self) -> None:
        model_selections = dict(
            cross_validation_of_the_same_estimator="""
                scores = sklearn.model_selection.cross_val_score(model, X, y)
                """,
            grid_search_over_another_estimator="""
                _search_estimator = sklearn.ensemble.RandomForestClassifier()
                _param_grid = {"n_estimators": [10]}
                search = sklearn.model_selection.GridSearchCV(_search_estimator, _param_grid)
                _search_result = search.fit(X, y)
                """,
        )
        evaluation = dedent("""
            Xtrain = X[100:]
            ytrain = y[100:]
            Xtest = X[:100]
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)
        for model_selection in model_selections.values():
            # The model selection comes before the evaluation, and after it. Either way, the subscripts are reported at
            # the prediction.
            for body in (dedent(model_selection) + evaluation, evaluation + dedent(model_selection)):
                source = _source(body=body)

                self._assert_reports_predict(source)


class TestNonOverlappingDataTracing(_NonOverlappingDataTestCase):
    """Which calls are compared, and what happens when their data can't be traced."""

    def test_allows_single_file_training_without_prediction_data(self) -> None:
        source = _source(body="""
            _result = model.fit(X, y)
            """)

        self._assert_allows(source)

    def test_allows_prediction_of_an_estimator_fitted_on_the_training_output(self) -> None:
        # The other estimator is fitted on all data, which contains the test data, but it doesn't make the prediction.
        source = _source(body=_two_estimators(predicting_model="first_model"))

        self._assert_allows(source)

    def test_reports_prediction_of_an_estimator_fitted_on_all_data(self) -> None:
        # The estimator that makes the prediction is fitted on all data, which contains the test data.
        source = _source(body=_two_estimators(predicting_model="second_model"))

        self._assert_reports_predict(source)

    def test_raises_for_test_data_of_unknown_origin(self) -> None:
        # The comprehension can't be traced, and it could be built from the training data.
        source = _source(body="""
            Xtrain = X[100:]
            ytrain = y[100:]
            _columns = {name: X[name] for name in names}
            Xtest = pandas.DataFrame(_columns)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        with pytest.raises(DilleException):
            self.walk_script(source)


class TestNonOverlappingDataInWrappers(DilleCheckerTestCase):
    """The rules of the wrappers that train a random forest (e.g., `GCV-0203`), at the wrappers' predict-like calls."""

    RUN_SAFE = False
    TARGET_RULES = [f"{prefix}-0203" for prefix in _WRAPPER_CONSTRUCTORS]

    def test_reports_overlapping_data_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="model", train_data="Xtrain", train_labels="ytrain", test_data="Xtest")
        ast = self.walk_script(source)

        expected = [
            RegexMessageTest.from_node(
                f"{prefix}-0203-.*", find_node(ast.body, string_match(f"wrapper_{prefix}.predict")).value
            )
            for prefix in _WRAPPER_CONSTRUCTORS
        ]
        assert_adds_messages_strict(self, *expected)

    def test_allows_split_data_at_all_wrappers(self) -> None:
        source = _wrapper_source(
            estimator="model", train_data="Xsplit_train", train_labels="ysplit_train", test_data="Xsplit_test"
        )

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_allows_overlapping_data_for_non_forest_estimator_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="tree", train_data="Xtrain", train_labels="ytrain", test_data="Xtest")

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_reports_overlapping_data_at_every_evaluation_endpoint_of_grid_search(self) -> None:
        source = _source(body="""
            param_grid = {"max_depth": [2, 4]}
            search = sklearn.model_selection.GridSearchCV(model, param_grid)
            Xtrain = X[100:]
            ytrain = y[100:]
            Xtest = X[:100]
            ytest = y[:100]
            _result = search.fit(Xtrain, ytrain)
            predictions = search.predict(Xtest)
            probabilities = search.predict_proba(Xtest)
            log_probabilities = search.predict_log_proba(Xtest)
            score = search.score(Xtest, ytest)
            decisions = search.decision_function(Xtest)
            """)
        ast = self.walk_script(source)

        # The forest has no `decision_function`, so a grid search over it can't call it either, and it isn't reported.
        expected = [
            RegexMessageTest.from_node("GCV-0203-.*", find_node(ast.body, string_match(f"search.{endpoint}(")).value)
            for endpoint in ("predict", "predict_proba", "predict_log_proba", "score")
        ]
        assert_adds_messages_strict(self, *expected)


def _nested_splits(*, unshuffled_split: str | None) -> dict[str, str]:
    """
    Per data that is split off first (validation, training, or test data), the two `train_test_split` calls that split
    `X` and `y` into training, test, and validation data. The split that `unshuffled_split` names ("first" or
    "second") doesn't shuffle; the others are random.
    """
    first_options = "shuffle=_shuffle" if unshuffled_split == "first" else "random_state=_seed"
    second_options = "shuffle=_shuffle" if unshuffled_split == "second" else "random_state=_seed"
    nested_splits = {split_off_first: dedent(f"""
            _seed = 0
            _shuffle = False
            {first_outputs} = sklearn.model_selection.train_test_split(X, y, {first_options})
            {second_outputs} = sklearn.model_selection.train_test_split({second_inputs}, {second_options})
            """) for split_off_first, (first_outputs, second_inputs, second_outputs) in _NESTED_SPLIT_OUTPUTS.items()}
    return nested_splits


def _fit_and_predict(*, evaluated_data: str) -> str:
    """Fits `model` on `Xtrain` and `ytrain`, and then evaluates it on `evaluated_data`."""
    statements = dedent(f"""
        _result = model.fit(Xtrain, ytrain)
        predictions = model.predict({evaluated_data})
        """)
    return statements


def _splitter_constructions() -> dict[str, str]:
    """Per cross-validation splitter, the statements that construct it as `splitter_<name>`."""
    # The arguments that make the constructors valid, as source code.
    arguments_by_splitter = dict(
        LeaveOneGroupOut=dict(),
        LeaveOneOut=dict(),
        LeavePGroupsOut=dict(n_groups="2"),
        LeavePOut=dict(p="2"),
        PredefinedSplit=dict(test_fold="y"),
        RepeatedKFold=dict(n_splits="5", n_repeats="2"),
        RepeatedStratifiedKFold=dict(n_splits="5", n_repeats="2"),
    )
    default_arguments = dict(n_splits="5")
    constructions = dict()
    for endpoint in sorted(CROSS_VALIDATION_SPLITTER_ENDPOINTS):
        name = endpoint.rsplit(sep=".", maxsplit=1)[-1]
        arguments = arguments_by_splitter.get(name, default_arguments)
        # Preprocessing assigns each argument to a name of its own.
        argument_names = {parameter: f"_{parameter}_{name}" for parameter in arguments}
        statements = [f"{argument_names[parameter]} = {value}" for parameter, value in arguments.items()]
        keywords = ", ".join(f"{parameter}={argument_name}" for parameter, argument_name in argument_names.items())
        statements.append(f"splitter_{name} = sklearn.model_selection.{name}({keywords})")
        constructions[name] = "\n".join(statements)
    return constructions


def _two_estimators(*, predicting_model: str) -> str:
    """
    Fits `first_model` on the training output of a split and `second_model` on all data, and then predicts the test
    output with `predicting_model`.
    """
    statements = dedent(f"""
        _train_size = 0.8
        _seed = 42
        Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
            X, y, train_size=_train_size, random_state=_seed
        )
        first_model = sklearn.ensemble.RandomForestClassifier()
        second_model = sklearn.ensemble.RandomForestClassifier()
        _first_result = first_model.fit(Xtrain, ytrain)
        _second_result = second_model.fit(X, y)
        predictions = {predicting_model}.predict(Xtest)
        """)
    return statements


def _source_loading_the_same_file_twice(*, second_load: str) -> str:
    """
    Returns a script that loads `features.csv` as `features`, loads it again as `same_features` with `second_load`, and
    then trains on rows of the first load and evaluates on other rows of the second.
    """
    source = dedent("""
        import pandas
        import sklearn.ensemble

        _path = "features.csv"
        features = pandas.read_csv(_path)
        __SECOND_LOAD__
        _labels_path = "labels.csv"
        labels = pandas.read_csv(_labels_path)
        y = labels["y"]
        Xtrain = features[100:]
        ytrain = y[100:]
        Xtest = same_features[:100]
        model = sklearn.ensemble.RandomForestClassifier()
        _result = model.fit(Xtrain, ytrain)
        predictions = model.predict(Xtest)
        """)
    # Replacing the placeholder after `dedent` keeps multi-line loads from breaking its common indentation.
    source = source.replace("__SECOND_LOAD__", second_load)
    return source


def _wrapper_source(*, estimator: str, train_data: str, train_labels: str, test_data: str) -> str:
    """Fits every wrapper of `estimator` on `train_data` and `train_labels`, and then evaluates it on `test_data`."""
    wrapper_calls = "\n".join(f"""
            wrapper_{prefix} = {constructor.replace(_ESTIMATOR, estimator)}
            _result_{prefix} = wrapper_{prefix}.fit({train_data}, {train_labels})
            predictions_{prefix} = wrapper_{prefix}.predict({test_data})
            """ for prefix, constructor in _WRAPPER_CONSTRUCTORS.items())
    source = _source(body="""
        import sklearn.calibration
        import sklearn.feature_selection

        param_grid = {"max_depth": [2, 4]}
        tree = sklearn.tree.DecisionTreeClassifier()
        Xtrain = X[100:]
        ytrain = y[100:]
        Xtest = X[:100]
        _seed = 0
        Xsplit_train, Xsplit_test, ysplit_train, ysplit_test = sklearn.model_selection.train_test_split(
            X, y, random_state=_seed
        )
        """)
    source += dedent(wrapper_calls)
    return source


def _source(*, body: str) -> str:
    """
    Returns a script that loads `X` and `y` and constructs `model`, followed by `body`. Like the checker, the tests get
    scripts in the canonical form of preprocessing: each call is assigned to a name, and its arguments are names. The
    rule doesn't read the files, so their paths don't exist.
    """
    source = dedent("""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection
        import sklearn.tree

        _feature_path = "features.csv"
        X = pandas.read_csv(_feature_path)
        _labels_path = "labels.csv"
        labels = pandas.read_csv(_labels_path)
        y = labels["y"]
        model = sklearn.ensemble.RandomForestClassifier()
        """)
    source += dedent(body)
    return source
