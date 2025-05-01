"""Class which test ChainIndexingPandasChecker."""

import importlib
import pylint.testutils

import dille.config
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body
from dille.tests.util import visit_nodes


class TestSklearnSVC(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)
        importlib.reload(dille.config)
        dille.config.initialize(force_reload=True)

    def test_violate_svc_range_is_equal(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"])
        visit_nodes(self.checker, body, max_idx=6)

        svc_call_node = body[7].value
        expected_msg_range = pylint.testutils.MessageTest(
            msg_id="data-has-equal-ranges",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        expected_msg_scale = pylint.testutils.MessageTest(
            msg_id="data-has-equal-scales",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg_scale, expected_msg_range):
            self.checker.visit_call(svc_call_node)

    def test_violate_svc_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        visit_nodes(self.checker, body, max_idx=6)

        svc_call_node = body[7].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id="target-classes-must-be-balanced",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)

    def test_violate_svc_precompute_square_matrix(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        # TODO: Implementing this requires auxiliary knowledge about the input data.
        # We can either get this by NOT sampling the input data (which should be
        # somewhat reasonable), or by acquiring these properties from previous function
        # calls (thus not computing anything ourselves).
        pass

        # body = load_data_based_script_as_ast_body(
        #     "simple_svm_precomputed.py", ["my_equal_data.csv", "my_data_labels.csv"])
        # run_all_assignments(self.checker, body)

        # svc_call_node = body[7].value
        # expected_msg = pylint.testutils.MessageTest(
        #     msg_id="kernel-compatibility-for-precomputed",
        #     node=svc_call_node,
        #     line=svc_call_node.lineno,
        #     end_line=svc_call_node.end_lineno,
        #     col_offset=svc_call_node.col_offset,
        #     end_col_offset=svc_call_node.end_col_offset,
        # )
        # with self.assertAddsMessages(expected_msg):
        #     self.checker.visit_call(svc_call_node)

    def test_non_violate_svc_precompute_square_matrix(self):
        # TODO: Implementing this also requires auxiliary knowledge about the input data.
        pass

        #     """Message should be added if there is a chain indexing on pandas dataframe."""

        #     body = load_data_based_script_as_ast_body(
        #         "simple_svm_precomputed.py", ["my_precomputed_kernel_data.csv", "my_data_labels.csv"])
        #     run_all_assignments(self.checker, body)

        #     svc_call_node = body[6].value
        #     expected_msg = pylint.testutils.MessageTest(
        #         msg_id="kernel-compatibility-for-precomputed",
        #         node=svc_call_node,
        #         line=svc_call_node.lineno,
        #         end_line=svc_call_node.end_lineno,
        #         col_offset=svc_call_node.col_offset,
        #         end_col_offset=svc_call_node.end_col_offset,
        #     )
        #     with self.assertAddsMessages(expected_msg):
        #         self.checker.visit_call(svc_call_node)

    def test_svm_predict(self):
        body = load_data_based_script_as_ast_body(
            "simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"]
        )
        visit_nodes(self.checker, body, max_idx=7)

        svc_call_node = body[8].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id="decision-function-shape-configuration",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)
