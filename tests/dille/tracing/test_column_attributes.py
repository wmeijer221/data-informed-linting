"""
Tests `is_column_attribute`, which decides whether an attribute is one of the columns of the traced object that it is read
from (e.g., `data.x1`). Every script loads a frame with the columns `x1`, `x2`, `x3`, `color` and `size`.
"""

from textwrap import dedent

import astroid
import astroid.nodes as nodes

from dille.tracing.column_attributes import is_column_attribute
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES


class TestIsColumnAttribute(DilleCheckerTestCase):
    """Whether an attribute is a column depends on the columns of its object where it is used, and on pandas' lookup order."""

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_recognizes_columns_that_are_read_or_assigned_as_attributes(self) -> None:
        ast = _walk_column_source(
            self,
            steps="""
                selected = data["x2"]
                data.x1 = selected
                read = data.color
                data["new"] = selected
                added = data.new
                """,
        )
        assigned_attribute = find_node(ast.body, string_match("data.x1 = ")).targets[0]
        read_attribute = find_node(ast.body, string_match("read = ")).value
        # A column that is added to the frame by assignment is one of its columns too (#169).
        added_attribute = find_node(ast.body, string_match("added = ")).value

        is_assigned_column = is_column_attribute(assigned_attribute, self.checker.state)
        is_read_column = is_column_attribute(read_attribute, self.checker.state)
        is_added_column = is_column_attribute(added_attribute, self.checker.state)

        assert is_assigned_column
        assert is_read_column
        assert is_added_column

    def test_rejects_attributes_that_are_not_columns(self) -> None:
        ast = _walk_column_source(
            self,
            steps="""
                shape = data.shape
                size = data.size
                missing = pandas.NA
                kept = data.x1
                dropped_columns = ["x1"]
                data = data.drop(columns=dropped_columns)
                dropped = data.x1
                """,
        )
        # The precondition of the last case: before `x1` is dropped, the same attribute is a column.
        kept = find_node(ast.body, string_match("kept = ")).value
        assert is_column_attribute(kept, self.checker.state)
        cases = [
            ("shape = ", "an attribute of the frame"),
            ("size = ", "an attribute of the frame, which pandas resolves before the column of the same name"),
            ("missing = ", "an attribute of a name that isn't traced (a module)"),
            ("dropped = ", "an attribute that is no longer a column where it is used"),
        ]
        for statement, case in cases:
            attribute = find_node(ast.body, string_match(statement)).value

            is_column = is_column_attribute(attribute, self.checker.state)

            assert not is_column, case


def _walk_column_source(test_case: DilleCheckerTestCase, *, steps: str) -> nodes.Module:
    """
    Walks a script that loads the frame `data` and then runs `steps` through the checker, and returns the walked AST. Whether
    an attribute is a column depends on the frame's columns, so the script loads a dataset.
    """
    source = dedent(f"""
        import pandas
        data_path = r"{get_dataset_path("mixed_dataset_with_missing_values")}"
        data = pandas.read_csv(data_path)
        """)
    source += dedent(steps)
    ast = astroid.parse(source)
    test_case.walk(ast)
    return ast
