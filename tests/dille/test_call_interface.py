import astroid

from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.data_tracer import DataTracer
from tests.util.checker_test_case_with_args import DilleCheckerTestCase


class TestConstantHelper(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    # TODO: Enable this again when `test_get_constant_from_name_after_augassign` is reimplemented.
    # def setup_method(self):
    # HACK: you should just inherit this thing, but multiple inheritance doesn't work.
    # self.utest_testcase = unittest.TestCase()
    # return super().setup_method()

    def test_get_constant_from_name_simple(self):
        source = """
import sklearn.svm
my_kernel = 'linear'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        dt: DataTracer = self.checker._data_tracer
        call = tree.body[2].value
        kwargs = build_enriched_kwargs_from_call(call, dt)
        const = kwargs.get_const("kernel")

        assert const == "linear"

    def test_get_constant_from_name_after_reassign(self):
        source = """
import sklearn.svm
my_kernel = 'linear'
my_kernel = 'poly'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        dt: DataTracer = self.checker._data_tracer
        call = tree.body[3].value
        kwargs = build_enriched_kwargs_from_call(call, dt)
        const = kwargs.get_const("kernel")

        assert const == "poly"


# TODO: This should raise the below error, but doesn't currently, as augmentation
# assignments are not traced in the datatracer, so it just skips them entirely.
#     def test_get_constant_from_name_after_augassign(self):
#         source = """
# import sklearn.svm
# my_kernel = 'lin'
# my_kernel += 'ear'
# svc = sklearn.svm.SVC(kernel=my_kernel)
# """
#         tree = astroid.parse(source)
#         self.walk(tree)

#         dt: DataTracer = self.checker._data_tracer
#         call = tree.body[2].value
#         kwargs = extract_call_arguments_from_node(call, dt)

#         with self.utest_testcase.assertRaises(DilleNotImplementedError):
#             _ = kwargs.get_const('kernel')
