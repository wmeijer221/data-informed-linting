"""Class which test ChainIndexingPandasChecker."""

import astroid
import pytest
import pylint.testutils


from dille.tracing.call_tracer import CallTracer, NoSuchCallException
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker


class TestCallTracer(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()

        self.script = """
        import sklearn.svm
        svc = sklearn.svm.SVC()
        svc.fit(X, y)
        q = svc.predict(X1)
        """

        tree = astroid.parse(self.script)
        self.body = tree.body
        self.walk(tree)

    def test_assign_new_object(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(data_tracer=self.checker._data_tracer)
        tracer.add_trace(self.body[1])
        call = self.body[2].value
        trace = tracer.get_trace(call)
        assert trace is not None
        assert len(trace) == 1

    def test_assign_new_call(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(data_tracer=self.checker._data_tracer)
        con_call = self.body[1]
        tracer.add_trace(con_call)
        fit_call = self.body[2].value
        tracer.add_trace(fit_call)
        trace = tracer.get_trace(fit_call)
        assert len(trace) == 2

    def test_assign_new_call2(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(data_tracer=self.checker._data_tracer)
        con_call = self.body[1]
        tracer.add_trace(con_call)
        fit_call = self.body[2].value
        tracer.add_trace(fit_call)
        predict_call = self.body[3].value
        tracer.add_trace(predict_call)
        trace = tracer.get_trace(predict_call)
        assert len(trace) == 3

    def test_get_last_call_of_type(self):
        tracer = CallTracer(data_tracer=self.checker._data_tracer)
        con_call = self.body[1]
        tracer.add_trace(con_call)
        fit_call = self.body[2].value
        tracer.add_trace(fit_call)
        predict_call = self.body[3].value
        tracer.add_trace(predict_call)

        with pytest.raises(NoSuchCallException):
            call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.predict")

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.fit")
        assert call == fit_call

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC")
        assert call == con_call.value

    def test_get_constructor_of(self):
        tracer = CallTracer(data_tracer=self.checker._data_tracer)
        con_call = self.body[1]
        tracer.add_trace(con_call)
        fit_call = self.body[2].value
        tracer.add_trace(fit_call)
        predict_call = self.body[3].value
        tracer.add_trace(predict_call)
        # NOTE: This throws a bunch of errors, because the script we're using doesn't define X and y.
        call = tracer.get_constructor_of(predict_call)
        assert call == con_call.value
