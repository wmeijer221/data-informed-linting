
import astroid
import unittest

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.data_tracer import DataTracer
from dille.tracing.constant_helper import DilleKwargs
from dille.util.astroid.call_interface import extract_call_arguments_from_node
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


class TestConstantHelper(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        # HACK: you should just inherit this thing, but multiple inheritance doesn't work.
        self.utest_testcase = unittest.TestCase()
        return super().setup_method()

    def test_get_constant_from_name_simple(self):
        source = """
my_kernel = 'linear'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        dt: DataTracer = self.checker._data_tracer
        call = tree.body[1].value
        kwargs = extract_call_arguments_from_node(call)
        ch = DilleKwargs(kwargs=kwargs, data_tracer=dt)
        const = ch.get_const('kernel')

        assert const == 'linear'

    def test_get_constant_from_name_after_reassign(self):
        source = """
my_kernel = 'linear'
my_kernel = 'poly'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        dt: DataTracer = self.checker._data_tracer
        call = tree.body[2].value
        kwargs = extract_call_arguments_from_node(call)
        ch = DilleKwargs(kwargs=kwargs, data_tracer=dt)
        const = ch.get_const('kernel')

        assert const == 'poly'


# TODO: This should raise the below error, but doesn't currently, as augmentation
# assignments are not traced in the datatracer, so it just skips them entirely.
#     def test_get_constant_from_name_after_augassign(self):
#         source = """
# my_kernel = 'lin'
# my_kernel += 'ear'
# svc = sklearn.svm.SVC(kernel=my_kernel)
# """
#         tree = astroid.parse(source)
#         self.walk(tree)

#         dt: DataTracer = self.checker._data_tracer
#         call = tree.body[2].value
#         kwargs = extract_call_arguments_from_node(call)
#         ch = DilleKwargs(kwargs=kwargs, data_tracer=dt)

#         with self.utest_testcase.assertRaises(DilleNotImplementedError):
#             _ = ch.get_const('kernel')
