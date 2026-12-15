from textwrap import dedent

from astroid import nodes

from dille.rules.evaluators.sklearn_endpoint_sets import CROSS_VALIDATION_ENDPOINTS, CROSS_VALIDATION_SPLITTER_ENDPOINTS
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_CV_SPLITTERS = [ele.split(".")[-1] for ele in CROSS_VALIDATION_SPLITTER_ENDPOINTS]
_CV_EVALUATORS = [ele.split(".")[-1] for ele in CROSS_VALIDATION_ENDPOINTS]

_MISSING_CV_ID = "RFC-0201"

# Additional arguments that make the generated calls valid scikit-learn calls.
_CV_EVALUATOR_EXTRA_ARGUMENTS = {
    "validation_curve": ', param_name="max_depth", param_range=[1, 2]',
}
_CV_SPLITTER_ARGUMENTS = {
    "LeavePGroupsOut": "n_groups=2",
    "LeavePOut": "p=2",
    "PredefinedSplit": "test_fold=test_fold",
}


class TestMissingCrossValidation(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_MISSING_CV_ID]

    def test_fit_without_cross_validation_is_reported(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_cross_validation_evaluator_for_same_estimator_is_allowed(self) -> None:
        evaluator_calls = "\n".join(
            f"sklearn.model_selection.{name}(model, X, y{_CV_EVALUATOR_EXTRA_ARGUMENTS.get(name, '')})"
            for name in _CV_EVALUATORS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += evaluator_calls + "\n"
        source += "model.fit(X, y)"
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_supported_splitters_passed_to_cross_validation_are_allowed(self) -> None:
        evaluator_calls = "\n".join(
            f"sklearn.model_selection.cross_val_score("
            f"model, X, y, groups=groups, cv=sklearn.model_selection.{splitter}({_CV_SPLITTER_ARGUMENTS.get(splitter, '')}))"
            for splitter in _CV_SPLITTERS
        )
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            groups = pandas.read_csv("groups.csv")
            test_fold = pandas.read_csv("test_folds.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += evaluator_calls + "\n"
        source += "model.fit(X, y)"
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_manual_kfold_iteration_with_fit_in_loop_is_allowed(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("features.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_manual_kfold_iteration_over_named_iterator_is_allowed(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("features.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            folds = splitter.split(X)
            for train_indices, test_indices in folds:
                model.fit(X[train_indices], y[train_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_allows_fit_in_a_loop_over_numbered_folds(self) -> None:
        # Preprocessing leaves the loop's iterable as written, so the number that `enumerate` starts at is not extracted.
        numbered_folds = [
            "enumerate(splitter.split(X))",
            "enumerate(splitter.split(X), 1)",
            "enumerate(splitter.split(X), start=1)",
        ]
        for folds in numbered_folds:
            source = dedent(f"""
                import pandas
                import sklearn.ensemble
                import sklearn.model_selection

                _feature_path = "features.csv"
                X = pandas.read_csv(_feature_path)
                _labels_path = "labels.csv"
                labels = pandas.read_csv(_labels_path)
                y = labels["y"]
                model = sklearn.ensemble.RandomForestClassifier()
                _n_splits = 5
                splitter = sklearn.model_selection.KFold(n_splits=_n_splits)
                for fold, (train_indices, test_indices) in {folds}:
                    Xtrain = X.iloc[train_indices]
                    ytrain = y.iloc[train_indices]
                    _result = model.fit(Xtrain, ytrain)
                """)
            self.walk_script(source)

            assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_unconsumed_manual_kfold_splits_do_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            splits = splitter.split(X)
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_grid_search_with_splitter_for_same_estimator_is_allowed(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            from sklearn.experimental import enable_halving_search_cv
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            search = sklearn.model_selection.GridSearchCV(
                model, {"n_estimators": [10]}, cv=sklearn.model_selection.StratifiedKFold()
            )
            search.fit(X, y)
            random_search = sklearn.model_selection.RandomizedSearchCV(
                model, {"n_estimators": [10]}, n_iter=1, cv=sklearn.model_selection.ShuffleSplit()
            )
            random_search.fit(X, y)
            halving_search = sklearn.model_selection.HalvingGridSearchCV(model, {"n_estimators": [10]})
            halving_search.fit(X, y)
            halving_random_search = sklearn.model_selection.HalvingRandomSearchCV(
                model, {"n_estimators": [10]}, n_candidates=1
            )
            halving_random_search.fit(X, y)
            model.fit(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _MISSING_CV_ID)

    def test_unfitted_grid_search_does_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            search = sklearn.model_selection.GridSearchCV(model, {"n_estimators": [10]})
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_unused_splitter_does_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            cv = sklearn.model_selection.KFold()
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_cross_validation_for_another_estimator_does_not_count(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            other_model = sklearn.ensemble.RandomForestClassifier()
            sklearn.model_selection.cross_val_score(other_model, X, y)
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call: nodes.Expr = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)


class TestMissingCrossValidationWithUnresolvableCalls(DilleCheckerTestCase):
    # `CallNameResolver.resolve` only returns `None` for unresolvable calls in safe mode; otherwise, it raises when the
    # checker visits that call (#119).
    RUN_SAFE = True
    TARGET_RULES = [_MISSING_CV_ID]

    def test_reports_fit_without_cross_validation_in_module_with_grid_search_and_unresolvable_call(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection
            import sklearn.tree

            _feature_path = "features.csv"
            X = pandas.read_csv(_feature_path)
            _labels_path = "labels.csv"
            y = pandas.read_csv(_labels_path)
            Xtrain, Xtest = X[100:], X[:100]
            summary = Xtrain.describe()
            _search_estimator = sklearn.tree.DecisionTreeClassifier()
            _param_grid = {"max_depth": [2]}
            search = sklearn.model_selection.GridSearchCV(_search_estimator, _param_grid)
            _search_result = search.fit(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            _result = model.fit(Xtrain, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(_MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)
