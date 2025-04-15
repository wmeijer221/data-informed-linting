"""Class which test ChainIndexingPandasChecker."""

import astroid

import dille
import dille.checkers
import dille.checkers.object_call_tracer


class TestTestDatasetRead:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        self.script = """
        import sklearn
        svc = sklearn.svm.SVC()
        svc.fit(X, y)
        q = svc.predict(X1)
        """

        self.body = astroid.parse(self.script).body

    def test_assign_new_object(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        q = dille.checkers.object_call_tracer.ObjectCallTracer()
        success = q.add_new_object(self.body[1])
        assert success
        assert q.get_trace_from_call(self.body[2].value) is not None
        assert len(q.get_trace_from_call(self.body[2].value)) == 1

    def test_assign_new_call(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        q = dille.checkers.object_call_tracer.ObjectCallTracer()
        q.add_new_object(self.body[1])
        success = q.add_new_call(self.body[2].value)
        assert success
        assert len(q.get_trace_from_call(self.body[2].value)) == 2

    def test_assign_new_call2(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        q = dille.checkers.object_call_tracer.ObjectCallTracer()
        q.add_new_object(self.body[1])
        q.add_new_call(self.body[2].value)
        success = q.add_new_call(self.body[3].value)
        assert success
        assert len(q.get_trace_from_call(self.body[3].value)) == 3
