"""Class which test ChainIndexingPandasChecker."""

import astroid
import pylint.testutils

import dille
from dille.util.util import paths_exist


class TestTestDatasetRead(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = dille.plugin.DatasetApiConflict

    def test_dataset_read(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        data_path = r"./data/my_data.csv"
        label_path = r"./data/my_data_labels.csv"
        script = f"""
        import sklearn.svm
        import pandas
        df = pandas.read_csv(r'{data_path}')
        X = df[['x1', 'x2', 'x4']]
        df_labels = pandas.read_csv(r'{label_path}')
        y = df_labels[['y']]
        svc = sklearn.svm.SVC(kernel='linear')
        svc.fit(X, y)
        """

        assert paths_exist(data_path, label_path)
        body = astroid.parse(script).body

        for node in body[2:6]:
            self.checker.visit_assign(node)

        svc_call_node = body[7].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id="data-api-conflict",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)
