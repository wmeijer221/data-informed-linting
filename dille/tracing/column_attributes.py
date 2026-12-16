"""
Decides whether an attribute is a column of the object it is read from (e.g., `df.a`). pandas resolves such an attribute to
the column (`df["a"]`), unless a frame has an attribute of that name.
"""

from collections.abc import Sequence
from functools import cache

import astroid.nodes as nodes
import pandas

from dille.base.checker_state import CheckerState
from dille.util.check_type import check_type

_COLUMNS_PROPERTY_NAME = "columns"


def is_column_attribute(node: nodes.NodeNG, state: CheckerState) -> bool:
    """
    Returns whether `node` is an attribute of a traced name that is one of the columns of the name's object at `node` (e.g.,
    `df.a`, where `df` has a column `a`). pandas looks up the attributes of a frame before its columns, so an attribute of
    `DataFrame` is never a column (e.g., `df.size`, even when `df` has a column `size`).
    """
    if not isinstance(node, nodes.Attribute | nodes.AssignAttr) or not isinstance(node.expr, nodes.Name):
        # Only an attribute of a name can be a column of a traced object.
        return False
    if node.attrname in _get_dataframe_attributes():
        # pandas reads and writes the attribute of the frame, also when the frame has a column of that name.
        return False
    # TODO: A Series counts as a frame with one column, its name (#102), so its name is taken as a column (e.g., `s.a`
    # after `s = df["a"]`), where pandas looks up the labels of its index instead.
    if not state.data_tracer.trace_exists(node.expr):
        # The script doesn't assign the name, so it isn't data (e.g., the module in `numpy.nan`).
        return False
    columns = state.property_resolver.get_property(node.expr, _COLUMNS_PROPERTY_NAME)
    columns = check_type(columns, Sequence)
    is_column = node.attrname in columns
    return is_column


@cache
def _get_dataframe_attributes() -> frozenset[str]:
    """
    Returns the names of the attributes of a frame. pandas looks up all of them before the columns, the private ones (e.g.,
    `_flags`) included.
    """
    dataframe_attributes = frozenset(dir(pandas.DataFrame()))
    return dataframe_attributes
