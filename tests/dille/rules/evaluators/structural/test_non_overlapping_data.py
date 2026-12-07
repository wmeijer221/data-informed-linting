from textwrap import dedent

import pytest

from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluators.sklearn_endpoint_sets import CROSS_VALIDATION_SPLITTER_ENDPOINTS
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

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
            alias_of_the_training_data="""
                _seed = 42
                Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
                _parts = [Xtrain, Xval]
                Xtrain = pandas.concat(_parts)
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
                _result = model.fit(Xtrain, y)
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
        source = _source(body="""
            _train_size = 0.8
            _seed = 42
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=_train_size, random_state=_seed)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=_train_size, random_state=_seed)
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_data_from_separate_splits_with_different_seeds(self) -> None:
        source = _source(body="""
            _train_size = 0.8
            _seed = 42
            _other_seed = 7
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=_train_size, random_state=_seed)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=_train_size, random_state=_other_seed)
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_separate_splits_without_random_states(self) -> None:
        source = _source(body="""
            _train_size = 0.8
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=_train_size)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=_train_size)
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_allows_separate_splits_without_seeds_for_different_sources(self) -> None:
        feature_path = get_dataset_path("numeric_uniform_dataset")
        other_feature_path = get_dataset_path("numeric_unequally_scaled_dataset")
        labels_path = get_dataset_path("binary_labels")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            _feature_path = r"{feature_path}"
            X = pandas.read_csv(_feature_path)
            _other_feature_path = r"{other_feature_path}"
            Xother = pandas.read_csv(_other_feature_path)
            _labels_path = r"{labels_path}"
            labels = pandas.read_csv(_labels_path)
            y = labels["y"]
            _train_size = 0.8
            Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, train_size=_train_size)
            _, Xtest, _, ytest = sklearn.model_selection.train_test_split(Xother, y, train_size=_train_size)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)


class TestNonOverlappingDataInUnshuffledSplits(_NonOverlappingDataTestCase):
    """`train_test_split(..., shuffle=False)` isn't random, so it doesn't separate the data."""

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

    def test_reports_a_validation_split_without_shuffling(self) -> None:
        source = _source(body="""
            _seed = 0
            _shuffle = False
            Xtrainval, Xtest, ytrainval, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(Xtrainval, ytrainval, shuffle=_shuffle)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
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
        for splits in _nested_splits().values():
            source = _source(body=dedent(splits) + dedent(evaluation))

            self._assert_allows(source)

    def test_allows_evaluation_on_data_that_the_training_data_is_split_from(self) -> None:
        # Per data that is split off first: training on an output of the second split, and evaluating on its input, which
        # contains the training data (see `TestNonOverlappingDataOnDataContainingTheTrainingData`). When the training
        # data is split off first, the second split only separates the test and validation data.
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
        nested_splits = _nested_splits()
        for split_off_first, evaluation in evaluations.items():
            source = _source(body=dedent(nested_splits[split_off_first]) + dedent(evaluation))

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
        nested_splits = _nested_splits()
        for split_off_first, evaluation in evaluations.items():
            source = _source(body=dedent(nested_splits[split_off_first]) + dedent(evaluation))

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

    def test_allows_training_data_concatenated_from_split_outputs_other_than_the_test_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=_seed)
            _features = [Xtrain, Xval]
            Xtrain = pandas.concat(_features)
            _labels = [ytrain, yval]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_validation_rows_concatenated_into_training_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _features = [Xtrain, Xval]
            Xtrain = pandas.concat(_features)
            _labels = [ytrain, yval]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
            """)

        self._assert_reports_predict(source)

    def test_reports_a_subset_of_the_validation_rows_concatenated_into_training_data(self) -> None:
        source = _source(body="""
            _seed = 0
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            _feature_head = Xval[:10]
            _features = [Xtrain, _feature_head]
            Xtrain = pandas.concat(_features)
            _label_head = yval[:10]
            _labels = [ytrain, _label_head]
            ytrain = pandas.concat(_labels)
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
            """)

        self._assert_reports_predict(source)

    def test_reports_training_rows_concatenated_into_a_separately_loaded_test_set(self) -> None:
        train_path = get_dataset_path("numeric_uniform_dataset")
        test_path = get_dataset_path("numeric_unequally_scaled_dataset")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble

            _train_path = r"{train_path}"
            train = pandas.read_csv(_train_path)
            _test_path = r"{test_path}"
            new = pandas.read_csv(_test_path)
            _label_column = "y"
            X = train.drop(columns=_label_column)
            y = train["y"]
            _head_size = 100
            _head = X.head(_head_size)
            _parts = [new, _head]
            Xtest = pandas.concat(_parts)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(X, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataInManualCrossValidation(_NonOverlappingDataTestCase):
    """
    The training and test folds of a cross-validation splitter that is iterated in a loop around the evaluation.
    Preprocessing doesn't unroll these loops, so it assigns each fold to a name inside the loop.
    """

    def test_allows_folds_of_every_cross_validation_splitter(self) -> None:
        constructions = _splitter_constructions()
        loops = [constructions[name] + dedent(f"""
                for train_indices, test_indices in splitter_{name}.split(X):
                    Xtrain = X[train_indices]
                    ytrain = y[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                    Xtest = X[test_indices]
                    predictions = model.predict(Xtest)
                """) for name in constructions]
        source = _source(body="\n".join(loops))

        self._assert_allows(source)

    def test_allows_folds_in_other_loop_shapes(self) -> None:
        loops = dict(
            named_split_iterator="""
                splits = splitter.split(X)
                for train_indices, test_indices in splits:
                    Xtrain = X[train_indices]
                    _result = model.fit(Xtrain, y)
                    Xtest = X[test_indices]
                    predictions = model.predict(Xtest)
                """,
            numbered_folds="""
                for fold, (train_indices, test_indices) in enumerate(splitter.split(X)):
                    Xtrain = X[train_indices]
                    _result = model.fit(Xtrain, y)
                    Xtest = X[test_indices]
                    predictions = model.predict(Xtest)
                """,
            folds_selected_through_iloc="""
                for train_indices, test_indices in splitter.split(X):
                    Xtrain = X.iloc[train_indices]
                    _result = model.fit(Xtrain, y)
                    Xtest = X.iloc[test_indices]
                    predictions = model.predict(Xtest)
                """,
            folds_assigned_together="""
                for train_indices, test_indices in splitter.split(X):
                    Xtrain, Xtest = X.iloc[train_indices], X.iloc[test_indices]
                    _result = model.fit(Xtrain, y)
                    predictions = model.predict(Xtest)
                """,
            # Fold indices are positions, so they separate the rows of any data that both folds are selected from.
            folds_selected_from_other_data_than_the_split_data="""
                Xvalues = X.to_numpy()
                for train_indices, test_indices in splitter.split(X):
                    Xtrain = Xvalues[train_indices]
                    _result = model.fit(Xtrain, y)
                    Xtest = Xvalues[test_indices]
                    predictions = model.predict(Xtest)
                """,
        )
        for loop in loops.values():
            source = _source(body=_KFOLD_SPLITTER + dedent(loop))

            self._assert_allows(source)

    def test_allows_evaluation_on_data_that_contains_the_training_fold(self) -> None:
        # See `TestNonOverlappingDataOnDataContainingTheTrainingData`.
        evaluations = dict(
            full_data="predictions = model.predict(X)",
            training_fold="predictions = model.predict(Xtrain)",
        )
        for evaluation in evaluations.values():
            loop = f"""
                for train_indices, test_indices in splitter.split(X):
                    Xtrain = X[train_indices]
                    _result = model.fit(Xtrain, y)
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
                _result = model.fit(Xtrain, y)
                Xtest = X.iloc[test_indices]
                predictions = model.predict(Xtest)
            """))

        self._assert_reports_predict(source)

    def test_reports_indices_that_a_non_splitter_loop_yields(self) -> None:
        # The pairs aren't a literal, as preprocessing unrolls loops over literals.
        source = _source(body="""
            index_pairs = zip(train_index_sets, test_index_sets)
            for train_indices, test_indices in index_pairs:
                Xtrain = X[train_indices]
                _result = model.fit(Xtrain, y)
                Xtest = X[test_indices]
                predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataFromSeparateOrigins(_NonOverlappingDataTestCase):
    """Data from origins that only one side uses (e.g., separately loaded files), which are assumed to be disjoint."""

    def test_allows_train_and_test_data_from_different_csv_files(self) -> None:
        train_path = get_dataset_path("numeric_uniform_dataset")
        test_path = get_dataset_path("numeric_unequally_scaled_dataset")
        labels_path = get_dataset_path("binary_labels")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble

            _train_path = r"{train_path}"
            Xtrain = pandas.read_csv(_train_path)
            _test_path = r"{test_path}"
            Xtest = pandas.read_csv(_test_path)
            _labels_path = r"{labels_path}"
            labels = pandas.read_csv(_labels_path)
            ytrain = labels["y"]
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_overlapping_samples_from_the_same_file_loaded_twice(self) -> None:
        feature_path = get_dataset_path("numeric_uniform_dataset")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble

            _path = r"{feature_path}"
            features = pandas.read_csv(_path)
            _same_path = r"{feature_path}"
            _separator = ","
            same_features = pandas.read_csv(_same_path, sep=_separator)
            y = features["y"]
            Xtrain = features[100:]
            Xtest = same_features[:100]
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_overlapping_samples_from_a_parquet_file(self) -> None:
        # NOTE: No registered dataset is a Parquet file; the rule only needs the path, not the data.
        source = dedent("""
            import pandas
            import sklearn.ensemble

            _path = "features.parquet"
            X = pandas.read_parquet(_path)
            y = X["y"]
            Xtrain = X[100:]
            Xtest = X[:100]
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataInSamples(_NonOverlappingDataTestCase):
    """Data with a shared origin that is separated by other means than a random split, e.g., slicing or sampling."""

    def test_reports_overlapping_random_samples(self) -> None:
        source = _source(body="""
            _train_fraction = 0.8
            _test_fraction = 0.2
            _seed = 42
            Xtrain = X.sample(frac=_train_fraction, random_state=_seed)
            Xtest = X.sample(frac=_test_fraction, random_state=_seed)
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_overlapping_indexed_samples(self) -> None:
        source = _source(body="""
            Xtrain = X[100:]
            Xtest = X[:100]
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_resampling_with_replacement(self) -> None:
        # Resampled data has the same origin, and isn't separated by a random split. Whether a bootstrap may be evaluated
        # on its out-of-bag rows is still open (#138).
        source = _source(body="""
            import sklearn.utils

            _replace = True
            _seed = 42
            _other_seed = 7
            Xtrain = sklearn.utils.resample(X, replace=_replace, random_state=_seed)
            Xtest = sklearn.utils.resample(X, replace=_replace, random_state=_other_seed)
            _result = model.fit(Xtrain, y)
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
    """Model selection elsewhere in the module doesn't change the data of the evaluated call."""

    def test_reports_non_random_split_despite_cross_validation_of_the_same_estimator(self) -> None:
        source = _source(body="""
            scores = sklearn.model_selection.cross_val_score(model, X, y)
            Xtrain = X[100:]
            Xtest = X[:100]
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_non_random_split_when_model_selection_follows_the_prediction(self) -> None:
        source = _source(body="""
            Xtrain = X[100:]
            Xtest = X[:100]
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            _search_estimator = sklearn.ensemble.RandomForestClassifier()
            _param_grid = {"n_estimators": [10]}
            search = sklearn.model_selection.GridSearchCV(_search_estimator, _param_grid)
            _search_result = search.fit(X, y)
            """)

        self._assert_reports_predict(source)


class TestNonOverlappingDataTracing(_NonOverlappingDataTestCase):
    """Which calls are compared, and what happens when their data can't be traced."""

    def test_allows_single_file_training_without_prediction_data(self) -> None:
        source = _source(body="_result = model.fit(X, y)")

        self._assert_allows(source)

    def test_associates_prediction_with_its_estimator_fit(self) -> None:
        source = _source(body="""
            _train_size = 0.8
            _seed = 42
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
                X, y, train_size=_train_size, random_state=_seed
            )
            first_model = sklearn.ensemble.RandomForestClassifier()
            second_model = sklearn.ensemble.RandomForestClassifier()
            _first_result = first_model.fit(Xtrain, ytrain)
            _second_result = second_model.fit(X, y)
            predictions = first_model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_raises_for_test_data_of_unknown_origin(self) -> None:
        # The comprehension can't be traced, and it could be built from the training data.
        source = _source(body="""
            Xtrain = X[100:]
            _columns = {name: X[name] for name in names}
            Xtest = pandas.DataFrame(_columns)
            _result = model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        with pytest.raises(DilleException):
            self.walk_script(source)


class TestNonOverlappingDataInWrappers(DilleCheckerTestCase):
    """The rules of the wrappers that train a random forest (e.g., `GCV-0203`), at the wrappers' predict-like calls."""

    RUN_SAFE = False
    TARGET_RULES = [f"{prefix}-0203" for prefix in _WRAPPER_CONSTRUCTORS]

    def test_reports_overlapping_data_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="model", train_data="Xtrain", test_data="Xtest")
        ast = self.walk_script(source)

        expected = [
            RegexMessageTest.from_node(
                f"{prefix}-0203-.*", find_node(ast.body, string_match(f"wrapper_{prefix}.predict")).value
            )
            for prefix in _WRAPPER_CONSTRUCTORS
        ]
        assert_adds_messages_strict(self, *expected)

    def test_allows_split_data_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="model", train_data="Xsplit_train", test_data="Xsplit_test")

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_allows_overlapping_data_for_non_forest_estimator_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="tree", train_data="Xtrain", test_data="Xtest")

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_reports_overlapping_data_at_every_evaluation_endpoint_of_grid_search(self) -> None:
        source = _source(body="""
            param_grid = {"max_depth": [2, 4]}
            search = sklearn.model_selection.GridSearchCV(model, param_grid)
            Xtrain = X[100:]
            Xtest = X[:100]
            _result = search.fit(Xtrain, y)
            predictions = search.predict(Xtest)
            probabilities = search.predict_proba(Xtest)
            log_probabilities = search.predict_log_proba(Xtest)
            score = search.score(Xtest, y)
            decisions = search.decision_function(Xtest)
            """)
        ast = self.walk_script(source)

        # The forest has no `decision_function`, so a grid search over it can't call it either, and it isn't reported.
        expected = [
            RegexMessageTest.from_node("GCV-0203-.*", find_node(ast.body, string_match(f"search.{endpoint}(")).value)
            for endpoint in ("predict", "predict_proba", "predict_log_proba", "score")
        ]
        assert_adds_messages_strict(self, *expected)


def _nested_splits() -> dict[str, str]:
    """
    Per data that is split off first (validation, training, or test data), the two `train_test_split` calls that split
    `X` and `y` into training, test, and validation data.
    """
    nested_splits = dict(
        validation="""
            _seed = 0
            Xtraintest, Xval, ytraintest, yval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(Xtraintest, ytraintest, random_state=_seed)
            """,
        training="""
            _seed = 0
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=_seed)
            """,
        test="""
            _seed = 0
            Xtrainval, Xtest, ytrainval, ytest = sklearn.model_selection.train_test_split(X, y, random_state=_seed)
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(Xtrainval, ytrainval, random_state=_seed)
            """,
    )
    return nested_splits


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


def _wrapper_source(*, estimator: str, train_data: str, test_data: str) -> str:
    """Fits every wrapper of `estimator` on `train_data`, and then evaluates it on `test_data`."""
    wrapper_calls = "\n".join(f"""
            wrapper_{prefix} = {constructor.replace(_ESTIMATOR, estimator)}
            _result_{prefix} = wrapper_{prefix}.fit({train_data}, y)
            predictions_{prefix} = wrapper_{prefix}.predict({test_data})
            """ for prefix, constructor in _WRAPPER_CONSTRUCTORS.items())
    source = _source(body="""
        import sklearn.calibration
        import sklearn.feature_selection

        param_grid = {"max_depth": [2, 4]}
        tree = sklearn.tree.DecisionTreeClassifier()
        Xtrain = X[100:]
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
    scripts in the canonical form of preprocessing: each call is assigned to a name, and its arguments are names.
    """
    feature_path = get_dataset_path("numeric_uniform_dataset")
    labels_path = get_dataset_path("binary_labels")
    source = dedent(f"""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection
        import sklearn.tree

        _feature_path = r"{feature_path}"
        X = pandas.read_csv(_feature_path)
        _labels_path = r"{labels_path}"
        labels = pandas.read_csv(_labels_path)
        y = labels["y"]
        model = sklearn.ensemble.RandomForestClassifier()
        """)
    source += dedent(body)
    return source
