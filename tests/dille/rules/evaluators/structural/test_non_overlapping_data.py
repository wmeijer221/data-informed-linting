from textwrap import dedent

import pytest

from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluators.sklearn_endpoint_sets import CROSS_VALIDATION_SPLITTER_ENDPOINTS
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_from,
    assert_not_adds_messages_from,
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


class TestNonOverlappingData(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_NON_OVERLAPPING_DATA_ID]

    def _assert_reports_predict(self, source: str) -> None:
        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)

    def _assert_allows(self, source: str) -> None:
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    # ── Identical data is left to S6 ─────────────────────────────────────────

    def test_allows_evaluation_on_identical_unsplit_data(self) -> None:
        source = _source(body="""
            model.fit(X, y)
            predictions = model.predict(X)
            """)

        self._assert_allows(source)

    def test_allows_evaluation_on_the_training_output_of_a_split(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=42)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtrain)
            """)

        self._assert_allows(source)

    def test_allows_evaluation_on_an_alias_of_the_training_data(self) -> None:
        source = _source(body="""
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=42)
            _parts = [Xtrain, Xval]
            Xtrain = pandas.concat(_parts)
            Xtest = Xtrain
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    # ── (a) Different outputs of the same split ──────────────────────────────

    def test_allows_data_split_with_one_train_test_split_call(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
                X, y, train_size=0.8, random_state=42
            )
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_allows_splitting_off_validation_data_before_splitting_training_and_test_data(self) -> None:
        source = _source(body="""
            Xtraintest, Xval, ytraintest, yval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(Xtraintest, ytraintest, random_state=0)
            model.fit(Xtrain, ytrain)
            test_predictions = model.predict(Xtest)
            validation_predictions = model.predict(Xval)
            model.fit(Xtraintest, ytraintest)
            final_predictions = model.predict(Xval)
            """)

        self._assert_allows(source)

    def test_allows_splitting_off_training_data_before_splitting_test_and_validation_data(self) -> None:
        source = _source(body="""
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=0)
            model.fit(Xtrain, ytrain)
            validation_predictions = model.predict(Xval)
            test_predictions = model.predict(Xtest)
            testval_predictions = model.predict(Xtestval)
            """)

        self._assert_allows(source)

    def test_allows_refitting_on_training_and_validation_data_before_testing(self) -> None:
        source = _source(body="""
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=0)
            model.fit(Xtrain, ytrain)
            validation_predictions = model.predict(Xval)
            _features = [Xtrain, Xval]
            Xfinal = pandas.concat(_features)
            _labels = [ytrain, yval]
            yfinal = pandas.concat(_labels)
            model.fit(Xfinal, yfinal)
            test_predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_evaluation_on_the_split_that_the_training_data_is_split_from(self) -> None:
        source = _source(body="""
            Xtraintest, Xval, ytraintest, yval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(Xtraintest, ytraintest, random_state=0)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtraintest)
            """)

        self._assert_reports_predict(source)

    def test_reports_evaluation_on_data_split_from_the_training_data(self) -> None:
        source = _source(body="""
            Xtrain, Xtestval, ytrain, ytestval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtest, Xval, ytest, yval = sklearn.model_selection.train_test_split(Xtestval, ytestval, random_state=0)
            model.fit(Xtestval, ytestval)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_allows_test_data_concatenated_from_test_outputs_only(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=0)
            _head = Xtest[:10]
            _parts = [Xtest, _head]
            Xtest = pandas.concat(_parts)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_validation_rows_concatenated_into_training_data(self) -> None:
        source = _source(body="""
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            _features = [Xtrain, Xval]
            Xtrain = pandas.concat(_features)
            _labels = [ytrain, yval]
            ytrain = pandas.concat(_labels)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
            """)

        self._assert_reports_predict(source)

    def test_reports_test_data_taken_from_the_training_output_of_a_split(self) -> None:
        source = _source(body="""
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtest = Xtrain[:50]
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_test_data_that_contains_the_training_output_of_a_split(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=0)
            _parts = [Xtrain, Xtest]
            Xall = pandas.concat(_parts)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xall)
            """)

        self._assert_reports_predict(source)

    def test_reports_test_data_that_is_the_input_of_a_split(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, random_state=0)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(X)
            """)

        self._assert_reports_predict(source)

    def test_reports_data_from_separate_splits_with_the_same_seed(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_data_from_separate_splits_with_different_seeds(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=7)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_separate_splits_without_random_states(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_allows_data_from_a_split_that_shuffles_explicitly(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=True)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_data_from_a_split_without_shuffling(self) -> None:
        # Preprocessing assigns each argument to a separate name before the checker sees it.
        source = _source(body="""
            _shuffle = False
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=_shuffle)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_a_validation_split_without_shuffling(self) -> None:
        source = _source(body="""
            Xtrainval, Xtest, ytrainval, ytest = sklearn.model_selection.train_test_split(X, y, random_state=0)
            Xtrain, Xval, ytrain, yval = sklearn.model_selection.train_test_split(Xtrainval, ytrainval, shuffle=False)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xval)
            """)

        self._assert_reports_predict(source)

    def test_raises_for_a_split_that_may_not_shuffle(self) -> None:
        source = _source(body="""
            import config

            _shuffle = config.shuffle
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, shuffle=_shuffle)
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        with pytest.raises(DilleException):
            self.walk_script(source)

    def test_allows_manual_cross_validation_splits(self) -> None:
        splitters = _splitter_constructors()
        source = _source(body="\n".join(f"""
                splitter_{name} = sklearn.model_selection.{constructor}
                for train_indices, test_indices in splitter_{name}.split(X):
                    model.fit(X[train_indices], y[train_indices])
                    predictions = model.predict(X[test_indices])
                """ for name, constructor in splitters.items()))

        self._assert_allows(source)

    def test_allows_named_manual_cross_validation_split_iterators(self) -> None:
        splitters = _splitter_constructors()
        source = _source(body="\n".join(f"""
                splitter_{name} = sklearn.model_selection.{constructor}
                splits_{name} = splitter_{name}.split(X)
                for train_indices, test_indices in splits_{name}:
                    model.fit(X[train_indices], y[train_indices])
                    predictions = model.predict(X[test_indices])
                """ for name, constructor in splitters.items()))

        self._assert_allows(source)

    def test_allows_manual_cross_validation_folds_selected_through_iloc(self) -> None:
        # NOTE: The folds are not assigned to names, as names assigned inside a loop that isn't unrolled can't be traced.
        source = _source(body="""
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X.iloc[train_indices], y)
                predictions = model.predict(X.iloc[test_indices])
            """)

        self._assert_allows(source)

    def test_allows_manual_cross_validation_folds_selected_from_other_data_than_the_split_data(self) -> None:
        # Fold indices are positions, so they separate the rows of any data that both folds are selected from.
        source = _source(body="""
            Xvalues = X.to_numpy()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(Xvalues[train_indices], y)
                predictions = model.predict(Xvalues[test_indices])
            """)

        self._assert_allows(source)

    def test_reports_manual_cross_validation_folds_selected_from_different_data(self) -> None:
        # The rows of `X` are in another order in `Xshuffled`, so the same positions select other rows.
        source = _source(body="""
            _fraction = 1
            Xshuffled = X.sample(frac=_fraction)
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(Xshuffled.iloc[train_indices], y)
                predictions = model.predict(X.iloc[test_indices])
            """)

        self._assert_reports_predict(source)

    def test_reports_full_data_evaluated_in_a_manual_cross_validation_loop(self) -> None:
        source = _source(body="""
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X)
            """)

        self._assert_reports_predict(source)

    def test_reports_indices_that_a_non_splitter_loop_yields(self) -> None:
        source = _source(body="""
            index_pairs = [(train_indices_0, test_indices_0)]
            for train_indices, test_indices in index_pairs:
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X[test_indices])
            """)

        self._assert_reports_predict(source)

    # ── (b) Separate origins ─────────────────────────────────────────────────

    def test_allows_train_and_test_data_from_different_csv_files(self) -> None:
        train_path = get_dataset_path("numeric_uniform_dataset")
        test_path = get_dataset_path("numeric_unequally_scaled_dataset")
        labels_path = get_dataset_path("binary_labels")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble

            Xtrain = pandas.read_csv(r"{train_path}")
            Xtest = pandas.read_csv(r"{test_path}")
            labels = pandas.read_csv(r"{labels_path}")
            ytrain = labels["y"]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_allows_separate_splits_without_seeds_for_different_sources(self) -> None:
        feature_path = get_dataset_path("numeric_uniform_dataset")
        other_feature_path = get_dataset_path("numeric_unequally_scaled_dataset")
        labels_path = get_dataset_path("binary_labels")
        source = dedent(f"""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv(r"{feature_path}")
            Xother = pandas.read_csv(r"{other_feature_path}")
            labels = pandas.read_csv(r"{labels_path}")
            y = labels["y"]
            Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, train_size=0.8)
            _, Xtest, _, ytest = sklearn.model_selection.train_test_split(Xother, y, train_size=0.8)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_reports_training_rows_concatenated_into_a_separately_loaded_test_set(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train = pandas.read_csv("train.csv")
            new = pandas.read_csv("test.csv")
            X = train.drop(columns="y")
            y = train["y"]
            _head = X.head(100)
            _parts = [new, _head]
            Xtest = pandas.concat(_parts)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_overlapping_samples_from_the_same_file_loaded_twice(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            features = pandas.read_csv("features.csv")
            same_features = pandas.read_csv("features.csv", sep=",")
            y = features["y"]
            Xtrain = features[100:]
            Xtest = same_features[:100]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_overlapping_samples_from_a_parquet_file(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X = pandas.read_parquet("features.parquet")
            y = X["y"]
            Xtrain = X[100:]
            Xtest = X[:100]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    # ── Overlapping data ─────────────────────────────────────────────────────

    def test_reports_overlapping_random_samples(self) -> None:
        source = _source(body="""
            Xtrain = X.sample(frac=0.8, random_state=42)
            Xtest = X.sample(frac=0.2, random_state=42)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_overlapping_indexed_samples(self) -> None:
        source = _source(body="""
            Xtrain = X[100:]
            Xtest = X[:100]
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_resampling_with_replacement(self) -> None:
        # Resampled data has the same origin, and isn't separated by a split.
        source = _source(body="""
            import sklearn.utils

            Xtrain = sklearn.utils.resample(X, replace=True, random_state=42)
            Xtest = sklearn.utils.resample(X, replace=True, random_state=7)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_non_random_split_despite_cross_validation_of_the_same_estimator(self) -> None:
        # Cross-validating the estimator elsewhere doesn't change the data of the evaluated call.
        source = _source(body="""
            scores = sklearn.model_selection.cross_val_score(model, X, y)
            Xtrain = X[100:]
            Xtest = X[:100]
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self._assert_reports_predict(source)

    def test_reports_non_random_split_when_model_selection_follows_the_prediction(self) -> None:
        source = _source(body="""
            Xtrain = X[100:]
            Xtest = X[:100]
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            search = sklearn.model_selection.GridSearchCV(
                sklearn.ensemble.RandomForestClassifier(), {"n_estimators": [10]}
            )
            search.fit(X, y)
            """)

        self._assert_reports_predict(source)

    # ── Other ────────────────────────────────────────────────────────────────

    def test_allows_single_file_training_without_prediction_data(self) -> None:
        source = _source(body="model.fit(X, y)")

        self._assert_allows(source)

    def test_associates_prediction_with_its_estimator_fit(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
                X, y, train_size=0.8, random_state=42
            )
            first_model = sklearn.ensemble.RandomForestClassifier()
            second_model = sklearn.ensemble.RandomForestClassifier()
            first_model.fit(Xtrain, ytrain)
            second_model.fit(X, y)
            predictions = first_model.predict(Xtest)
            """)

        self._assert_allows(source)

    def test_raises_for_test_data_of_unknown_origin(self) -> None:
        # The comprehension can't be traced, and it could be built from the training data.
        source = _source(body="""
            Xtrain = X[100:]
            _columns = {name: X[name] for name in names}
            Xtest = pandas.DataFrame(_columns)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        with pytest.raises(DilleException):
            self.walk_script(source)


class TestNonOverlappingDataInSafeMode(DilleCheckerTestCase):
    # `CallNameResolver.resolve` only returns `None` for unresolvable calls in safe mode (#119).
    RUN_SAFE = True
    TARGET_RULES = [_NON_OVERLAPPING_DATA_ID]

    def test_reports_non_random_split_in_module_with_grid_search_and_unresolvable_call(self) -> None:
        source = _source(body="""
            Xtrain, Xtest = X[100:], X[:100]
            summary = Xtrain.describe()
            search = sklearn.model_selection.GridSearchCV(sklearn.tree.DecisionTreeClassifier(), {"max_depth": [2]})
            search.fit(X, y)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)
        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)


class TestNonOverlappingDataInWrappers(DilleCheckerTestCase):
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
        assert_adds_messages(self, *expected)

    def test_reports_overlapping_data_for_inline_forest_at_all_wrappers(self) -> None:
        source = _wrapper_source(estimator="sklearn.ensemble.RandomForestClassifier()", train_data="Xtrain", test_data="Xtest")
        ast = self.walk_script(source)

        expected = [
            RegexMessageTest.from_node(
                f"{prefix}-0203-.*", find_node(ast.body, string_match(f"wrapper_{prefix}.predict")).value
            )
            for prefix in _WRAPPER_CONSTRUCTORS
        ]
        assert_adds_messages(self, *expected)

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
            search.fit(Xtrain, y)
            predictions = search.predict(Xtest)
            probabilities = search.predict_proba(Xtest)
            log_probabilities = search.predict_log_proba(Xtest)
            score = search.score(Xtest, y)
            decisions = search.decision_function(Xtest)
            """)
        ast = self.walk_script(source)
        messages = self.linter.release_messages()

        expected = [
            RegexMessageTest.from_node("GCV-0203-.*", find_node(ast.body, string_match(f"search.{endpoint}(")).value)
            for endpoint in ("predict", "predict_proba", "predict_log_proba", "score")
        ]
        assert_adds_messages_from(messages, *expected)
        # The forest has no `decision_function`, so a grid search over it can't call it either.
        decision_call = find_node(ast.body, string_match("search.decision_function("))
        unexpected = RegexMessageTest.from_node("GCV-0203-.*", decision_call.value)
        assert_not_adds_messages_from(messages, unexpected)


def _source(*, body: str) -> str:
    feature_path = get_dataset_path("numeric_uniform_dataset")
    labels_path = get_dataset_path("binary_labels")
    source = dedent(f"""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection
        import sklearn.tree

        X = pandas.read_csv(r"{feature_path}")
        labels = pandas.read_csv(r"{labels_path}")
        y = labels["y"]
        model = sklearn.ensemble.RandomForestClassifier()
        """)
    source += dedent(body)
    return source


def _wrapper_source(*, estimator: str, train_data: str, test_data: str) -> str:
    """Fits every wrapper of `estimator` on `train_data`, and then evaluates it on `test_data`."""
    wrapper_calls = "\n".join(f"""
            wrapper_{prefix} = {constructor.replace(_ESTIMATOR, estimator)}
            wrapper_{prefix}.fit({train_data}, y)
            predictions_{prefix} = wrapper_{prefix}.predict({test_data})
            """ for prefix, constructor in _WRAPPER_CONSTRUCTORS.items())
    source = _source(body="""
        import sklearn.calibration
        import sklearn.feature_selection

        param_grid = {"max_depth": [2, 4]}
        tree = sklearn.tree.DecisionTreeClassifier()
        Xtrain = X[100:]
        Xtest = X[:100]
        Xsplit_train, Xsplit_test, ysplit_train, ysplit_test = sklearn.model_selection.train_test_split(X, y, random_state=0)
        """)
    source += dedent(wrapper_calls)
    return source


def _splitter_constructors() -> dict[str, str]:
    constructors = dict()
    for endpoint in sorted(CROSS_VALIDATION_SPLITTER_ENDPOINTS):
        name = endpoint.rsplit(".", 1)[-1]
        arguments = {
            "PredefinedSplit": "test_fold=y",
            "LeavePOut": "p=2",
            "LeavePGroupsOut": "n_groups=2",
        }.get(name, "n_splits=5")
        if name in {"LeaveOneOut", "LeaveOneGroupOut"}:
            arguments = ""
        if name in {"RepeatedKFold", "RepeatedStratifiedKFold"}:
            arguments = "n_splits=5, n_repeats=2"
        constructors[name] = f"{name}({arguments})"
    return constructors
