"""Class which test ChainIndexingPandasChecker."""

from pathlib import Path
from textwrap import dedent

import astroid
import pytest
from astroid import nodes

from dille.ast_transformation.transform import preprocess_pycode
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.call_tracer import CallTracer, CallTracerException
from dille.util.check_type import check_type
from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES


class TestCallTracer(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()

        self.script = """
        import pandas
        import sklearn.svm
        X = pandas.read_csv("features.csv")
        y = pandas.read_csv("labels.csv")
        X1 = pandas.read_csv("new_features.csv")
        svc = sklearn.svm.SVC()
        svc.fit(X, y)
        q = svc.predict(X1)
        """

        tree = astroid.parse(self.script)
        self.body = tree.body
        self.walk(tree)

    def test_assign_new_object(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        tracer.add_trace(self.body[5])
        call = self.body[6].value
        trace = tracer.get_trace(call)
        assert trace is not None
        assert len(trace) == 1

    def test_assign_new_call(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        trace = tracer.get_trace(fit_call)
        assert len(trace) == 2

    def test_assign_new_call2(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)
        trace = tracer.get_trace(predict_call)
        assert len(trace) == 3

    def test_get_last_call_of_type(self):
        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)

        with pytest.raises(CallTracerException):
            call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.predict")

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.fit")
        assert call == fit_call

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC")
        assert call == con_call.value

    def test_get_constructor_of(self):
        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)
        call = tracer.get_constructor_of(predict_call)
        assert call == con_call.value


class TestCallTracerThroughAliases(DilleCheckerTestCase):
    """
    The calls made on an object through any of its names. An alias (e.g., `model = rf`), which loop unrolling and function
    inlining create, is traced with the object that it refers to, and a name refers to another object once it is rebound.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_finds_calls_made_through_another_name_of_the_object(self) -> None:
        # Each case binds names to `rf` and `lr`, and lists the names that `fit` and `predict` are called through.
        cases = [
            ("model = rf", "model", "rf"),
            ("model = rf", "rf", "model"),
            ("model = rf\nother = model", "other", "rf"),
            ("model = rf\nother = rf", "model", "other"),
            ("model, other = rf, lr", "model", "rf"),
            ("model, other = rf, lr", "rf", "model"),
        ]
        for aliasing, fitted, predicted in cases:
            calls = dedent(f"""
                _ = {fitted}.fit(X, y)
                predictions = {predicted}.predict(X)
                """)
            ast = self._walk_source(setup=aliasing, calls=calls)
            fit_call = _find_call(ast, f"{fitted}.fit(")
            predict_call = _find_call(ast, f"{predicted}.predict(")

            last_fit = self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")
            trace = self.checker.state.call_tracer.get_trace(predict_call)

            assert last_fit is fit_call, aliasing
            assert trace == [fit_call, predict_call], aliasing

    def test_finds_calls_on_each_object_that_a_rebound_name_refers_to(self) -> None:
        # Loop unrolling binds the loop variable to each element in turn (e.g., `for model in [rf, lr]`).
        calls = dedent("""
            _ = model.fit(X, y)
            first_predictions = model.predict(X)
            model = lr
            _ = model.fit(X_validation, y)
            second_predictions = model.predict(X)
            rf_predictions = rf.predict(X)
            lr_predictions = lr.predict(X)
            """)
        ast = self._walk_source(setup="model = rf", calls=calls)
        rf_fit = _find_call(ast, "model.fit(X, y)")
        lr_fit = _find_call(ast, "model.fit(X_validation, y)")
        expected_fits = [
            ("first_predictions", rf_fit),
            ("second_predictions", lr_fit),
            ("rf_predictions", rf_fit),
            ("lr_predictions", lr_fit),
        ]
        for predictions, expected_fit in expected_fits:
            predict_call = _find_call(ast, f"{predictions} = ")

            last_fit = self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")

            assert last_fit is expected_fit, predictions

    def test_finds_calls_made_in_an_unrolled_loop(self, tmp_path: Path) -> None:
        # Loop unrolling binds the loop variable to each element in turn, and assigns it back to the element's name after
        # the element is fitted through it (#180).
        source = dedent("""
            import pandas
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.linear_model import LogisticRegression

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            rf = RandomForestClassifier()
            lr = LogisticRegression()
            for model in [rf, lr]:
                model.fit(X, y)
            rf_predictions = rf.predict(X)
            lr_predictions = lr.predict(X)
            """)
        preprocessed_source, _ = preprocess_pycode(source, tmp_path)
        ast = astroid.parse(preprocessed_source)
        self.walk(ast)
        rf_fit, lr_fit = [statement.value for statement in find_k_nodes(ast.body, 2, string_match(".fit("))]
        expected_calls = [
            ("rf_predictions", rf_fit, "rf = "),
            ("lr_predictions", lr_fit, "lr = "),
        ]
        for predictions, expected_fit, assignment in expected_calls:
            predict_call = _find_call(ast, f"{predictions} = ")
            expected_constructor = _find_call(ast, assignment)

            last_fit = self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")
            constructor = self.checker.state.call_tracer.get_constructor_of(predict_call)

            assert last_fit is expected_fit, predictions
            assert constructor is expected_constructor, predictions

    def test_raises_for_objects_that_are_fitted_through_a_name_of_another_object_only(self) -> None:
        # Each case fits through a name that doesn't refer to the object that `predicted` refers to at the prediction.
        cases = [
            ("model = rf\n_ = model.fit(X, y)\nmodel = lr", "model"),
            ("model = rf\nrf = sklearn.ensemble.RandomForestClassifier()\n_ = model.fit(X, y)", "rf"),
        ]
        for fits, predicted in cases:
            ast = self._walk_source(setup=fits, calls=f"predictions = {predicted}.predict(X)")
            predict_call = _find_call(ast, f"{predicted}.predict(")

            with pytest.raises(CallTracerException):
                self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")

    def test_finds_calls_made_through_names_that_are_not_traced(self) -> None:
        # A loop that isn't unrolled binds its variable without an assignment that the data tracer traces.
        calls = dedent("""
            for model in models:
                _ = model.fit(X, y)
                predictions = model.predict(X)
            """)
        ast = self._walk_source(setup="", calls=calls)
        fit_call = _find_call(ast, "model.fit(")
        predict_call = _find_call(ast, "model.predict(")

        last_fit = self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")

        assert last_fit is fit_call

    def test_finds_the_constructor_through_another_name_of_the_object(self) -> None:
        # Each case binds names to an object, and lists the name that `fit` is called through and the object's assignment.
        cases = [
            ("model = rf", "model", "rf = "),
            ("model, other = rf, lr", "model", "rf = "),
            ("model, other = rf, lr", "other", "lr = "),
            ("model = other = sklearn.ensemble.RandomForestClassifier()", "other", "model = other = "),
        ]
        for aliasing, fitted, assignment in cases:
            ast = self._walk_source(setup=aliasing, calls=f"_ = {fitted}.fit(X, y)")
            fit_call = _find_call(ast, f"{fitted}.fit(")
            expected_constructor = _find_call(ast, assignment)

            constructor = self.checker.state.call_tracer.get_constructor_of(fit_call)

            assert constructor is expected_constructor, aliasing

    def _walk_source(self, *, setup: str, calls: str) -> nodes.Module:
        """Walk a script that constructs `rf` and `lr`, runs `setup` (e.g., binds names to them), and then makes `calls`."""
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.linear_model

            X = pandas.read_csv("dataset.csv")
            X_validation = pandas.read_csv("validation_dataset.csv")
            y = pandas.read_csv("labels.csv")
            rf = sklearn.ensemble.RandomForestClassifier()
            lr = sklearn.linear_model.LogisticRegression()
            __SETUP__
            __CALLS__
            """)
        # Replacing the placeholders after `dedent` keeps multi-line snippets from breaking its common indentation.
        source = source.replace("__SETUP__", setup)
        source = source.replace("__CALLS__", calls)
        # The walked tree is returned, rather than a copy, as the tracer is queried with its nodes.
        ast = astroid.parse(source)
        self.walk(ast)
        return ast


def _find_call(ast: nodes.Module, code: str) -> nodes.Call:
    """Return the call that is assigned by the first statement that contains `code`."""
    statement = find_node(ast.body, string_match(code))
    call = check_type(statement.value, nodes.Call)
    return call
