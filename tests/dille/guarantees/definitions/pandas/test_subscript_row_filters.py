"""
Specifications of the row structure of subscripts: selecting columns keeps every row, whereas a boolean mask or a slice
keeps a number of rows that depends on the data. Compared with the values that pandas calculates.
"""

from textwrap import dedent

import pytest

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.tracing.data_tracer import DataTraceException
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
# The reason of SUB-0006, which a subscript that selects rows by a mask or a slice gives.
_ROW_FILTER_REASON = "A boolean mask or a slice keeps the rows that it selects, whose number depends on the data"
_MASKS_AND_SLICES = [
    'X = X[X["x3"] > 0]',
    """
    M = X["x3"] > 0
    X = X[M]
    """,
    """
    C = X["x3"]
    M = C.isin([1.0, 2.0])
    X = X[M]
    """,
    'X = X[(X["x3"] > 0) & (X["x2"] < 0)]',
    "X = X[10:20]",
    'X = X.loc[X["x3"] > 0]',
]


class TestSubscriptRows(FitArgumentTestCase):
    def _walk(self, selection: str) -> None:
        body = f'X = data[["x1", "x2", "x3"]]\n{dedent(selection).strip()}\ny = labels["y"]\n'
        self.walk_body(body, data=_MIXED, labels=_LABELS)

    @pytest.mark.parametrize(
        "selection,columns",
        [
            ('X = X[["x1", "x3"]]', ["x1", "x3"]),
            (
                """
                C = ["x2"]
                X = X[C]
                """,
                ["x2"],
            ),
        ],
    )
    def test_keeps_every_row_when_selecting_columns(self, selection: str, columns: list[str]):
        expected = load(_MIXED)[columns]
        self._walk(selection)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == expected.shape

    @pytest.mark.parametrize("selection", _MASKS_AND_SLICES)
    def test_does_not_derive_the_rows_of_masks_and_slices(self, selection: str):
        data = load(_MIXED)
        assert len(data[data["x3"] > 0]) < len(data)
        self._walk(selection)
        for property_name in ["row_count", "shape"]:
            cause = assert_not_derivable(lambda: self.fit_property("X", property_name), guarantee_prefix="SUB-0006")
            # The subscript itself is not derivable because it selects rows, rather than an operation that precedes it.
            assert cause.property_name == property_name
            assert cause.reason == _ROW_FILTER_REASON

    def test_does_not_implement_the_columns_of_masks_and_slices(self):
        """A mask or a slice keeps every column, but `columns_after_subscript` only resolves column selections."""
        selections = ['X = X[X["x3"] > 0]', 'X = X[(X["x3"] > 0) & (X["x2"] < 0)]', "X = X[10:20]"]
        for selection in selections:
            self._walk(selection)
            for property_name in ["columns", "column_count"]:
                error = assert_caused_by(lambda: self.fit_property("X", property_name), GuaranteeNotImplementedError)
                assert "Subscript guarantees do not support keys" in str(error), (selection, property_name)

    @pytest.mark.parametrize("selection", _MASKS_AND_SLICES)
    def test_keeps_the_frame_level_structure_of_masks_and_slices(self, selection: str):
        self._walk(selection)
        assert self.fit_property("X", "is_nd_array") is False

    @pytest.mark.xfail(
        strict=True,
        raises=DataTraceException,
        reason="The data tracer cannot build the keys of a subscript that selects rows, so its columns cannot be requested",
    )
    def test_keeps_the_dtypes_but_not_the_statistics_of_masks_and_slices(self):
        data = load(_MIXED)
        self._walk("X = X[10:20]")
        assert self.fit_property("X", "dtype", "x3") == str(data["x3"].dtype)
        # Removing rows cannot introduce missing values, but which values remain depends on the data.
        assert self.fit_property("X", "hasna", "x3") is False
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x3"), guarantee_prefix="SUB-0010")

    def test_keeps_the_statistics_when_selecting_columns(self):
        data = load(_MIXED)[["x1", "x3"]]
        self._walk('X = X[["x1", "x3"]]')
        for column in ["x1", "x3"]:
            assert self.fit_property("X", "nunique", column) == data[column].nunique(), column
            assert self.fit_property("X", "hasna", column) == data[column].hasnans, column
