from textwrap import dedent

import pytest

from dille.rules.evaluators.sklearn_endpoint_sets import CROSS_VALIDATION_SPLITTER_ENDPOINTS
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_NON_OVERLAPPING_DATA_ID = "RFC-0203"
_NON_OVERLAPPING_DATA_ID_PATTERN = f"{_NON_OVERLAPPING_DATA_ID}-.*"


class TestNonOverlappingData(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_NON_OVERLAPPING_DATA_ID]

    def test_allows_data_split_with_one_train_test_split_call(self) -> None:
        source = _source(body="""
            Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
                X, y, train_size=0.8, random_state=42
            )
            model.fit(Xtrain, ytrain)
            predictions = model.predict(Xtest)
            """)

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_allows_data_from_separate_splits_with_the_same_seed(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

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

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_reports_data_from_separate_splits_with_different_seeds(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=42)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8, random_state=7)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)

    def test_reports_separate_splits_without_random_states(self) -> None:
        source = _source(body="""
            Xtrain, _ = sklearn.model_selection.train_test_split(X, train_size=0.8)
            _, Xtest = sklearn.model_selection.train_test_split(X, train_size=0.8)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)

    def test_allows_separate_splits_with_matching_parameters(self) -> None:
        parameters = {
            "test_size": "test_size=0.2, random_state=42",
            "train_size": "train_size=0.8, random_state=42",
            "random_state": "train_size=0.8, random_state=42",
            "shuffle": "train_size=0.8, random_state=42, shuffle=True, stratify=None",
            "stratify": "train_size=0.8, random_state=42, stratify=y",
        }

        for parameter_values in parameters.values():
            source = _source(body=f"""
                    Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(X, y, {parameter_values})
                    _, Xtest, _, ytest = sklearn.model_selection.train_test_split(X, y, {parameter_values})
                    model.fit(Xtrain, ytrain)
                    predictions = model.predict(Xtest)
                    """)
            self.walk_script(source)

            assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_reports_separate_splits_with_different_parameters(self) -> None:
        parameters = {
            "test_size": ("test_size=0.2, random_state=42", "test_size=0.3, random_state=42"),
            "train_size": ("train_size=0.8, random_state=42", "train_size=0.7, random_state=42"),
            "random_state": ("train_size=0.8, random_state=42", "train_size=0.8, random_state=7"),
            "shuffle": (
                "train_size=0.8, random_state=42, shuffle=True, stratify=None",
                "train_size=0.8, random_state=42, shuffle=False, stratify=None",
            ),
            "stratify": (
                "train_size=0.8, random_state=42, stratify=y",
                "train_size=0.8, random_state=42, stratify=None",
            ),
        }

        for train_parameter, test_parameter in parameters.values():
            source = _source(body=f"""
                Xtrain, _, ytrain, _ = sklearn.model_selection.train_test_split(
                    X, y, {train_parameter}
                )
                _, Xtest, _, ytest = sklearn.model_selection.train_test_split(
                    X, y, {test_parameter}
                )
                model.fit(Xtrain, ytrain)
                predictions = model.predict(Xtest)
                """)
            ast = self.walk_script(source)
            predict_call = find_node(ast.body, string_match("model.predict"))

            expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
            assert_adds_messages(self, expected)
            self.linter.release_messages()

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

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_allows_single_file_training_without_prediction_data(self) -> None:
        source = _source(body="model.fit(X, y)")

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_allows_manual_cross_validation_splits(self) -> None:
        splitters = _splitter_constructors()
        source = _source(body="\n".join(f"""
                splitter_{name} = sklearn.model_selection.{constructor}
                for train_indices, test_indices in splitter_{name}.split(X):
                    model.fit(X[train_indices], y[train_indices])
                    predictions = model.predict(X[test_indices])
                """ for name, constructor in splitters.items()))

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_allows_named_manual_cross_validation_split_iterators(self) -> None:
        splitters = _splitter_constructors()
        source = _source(body="\n".join(f"""
                splitter_{name} = sklearn.model_selection.{constructor}
                splits_{name} = splitter_{name}.split(X)
                for train_indices, test_indices in splits_{name}:
                    model.fit(X[train_indices], y[train_indices])
                    predictions = model.predict(X[test_indices])
                """ for name, constructor in splitters.items()))

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    @pytest.mark.skip(reason="sklearn.utils.resample is not currently part of the non-overlapping data specification (#138).")
    def test_reports_resampling_with_replacement(self) -> None:
        # TODO: Define whether resampling with replacement should be reported as potential overlap (#138).
        source = _source(body="""
            Xtrain = sklearn.utils.resample(X, replace=True, random_state=42)
            Xtest = sklearn.utils.resample(X, replace=True, random_state=7)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)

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

        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _NON_OVERLAPPING_DATA_ID_PATTERN)

    def test_reports_overlapping_random_samples(self) -> None:
        source = _source(body="""
            Xtrain = X.sample(frac=0.8, random_state=42)
            Xtest = X.sample(frac=0.2, random_state=42)
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)

    def test_reports_overlapping_indexed_samples(self) -> None:
        source = _source(body="""
            Xtrain = X[100:]
            Xtest = X[:100]
            model.fit(Xtrain, y)
            predictions = model.predict(Xtest)
            """)

        ast = self.walk_script(source)
        predict_call = find_node(ast.body, string_match("model.predict"))

        expected = RegexMessageTest.from_node(_NON_OVERLAPPING_DATA_ID_PATTERN, predict_call.value)
        assert_adds_messages(self, expected)


def _source(*, body: str) -> str:
    feature_path = get_dataset_path("numeric_uniform_dataset")
    labels_path = get_dataset_path("binary_labels")
    source = dedent(f"""
        import pandas
        import sklearn.ensemble
        import sklearn.model_selection

        X = pandas.read_csv(r"{feature_path}")
        labels = pandas.read_csv(r"{labels_path}")
        y = labels["y"]
        model = sklearn.ensemble.RandomForestClassifier()
        """)
    source += dedent(body)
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
