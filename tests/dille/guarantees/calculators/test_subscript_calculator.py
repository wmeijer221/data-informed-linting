"""
Specifications of the values that the subscript calculators look up: the columns that a key selects (e.g., `cols` in
`data[cols]`), and whether a name holds a Series (e.g., `data["color"]`). Guarantees pass these names as they appear at
the call, so each case is resolved through an alias and through a tuple alias (e.g., `a, b = x, y`).
"""

from textwrap import dedent

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_ALIAS_KINDS = ("alias", "tuple alias")


class TestSubscriptCalculatorsThroughAliases(FitArgumentTestCase):
    """
    The calculators look up the value of the object that a name refers to. The data tracer only follows a tuple alias to
    that object for its canonical name, so the calculators resolve the canonical name first (#167).
    """

    def test_resolves_the_columns_selected_through_an_alias(self) -> None:
        expected = load(_MIXED)[["x1", "x2"]].columns.tolist()
        for kind in _ALIAS_KINDS:
            body = dedent("""
                feature_columns = ["x1", "x2"]
                target_column = "x3"
                """)
            body += _alias(kind, aliases=dict(columns="feature_columns", target="target_column"))
            body += 'X = data[columns]\ny = labels["y"]\n'
            self.walk_body(body, data=_MIXED, labels=_LABELS)
            assert self.fit_property("X", "columns") == expected, kind

    def test_maps_a_series_selected_through_an_alias(self) -> None:
        # Only a Series accepts a dict as its mapper.
        mapping = {"red": 0, "green": 1}
        expected = load(_MIXED)["color"].map(mapping).value_counts().to_dict()
        for kind in _ALIAS_KINDS:
            body = _series_source(kind) + f"mapping = {mapping!r}\nX = selected.map(mapping)\n"
            self.walk_body(body, data=_MIXED, labels=_LABELS)
            assert self.fit_property("X", "value_counts", "color") == expected, kind

    def test_filters_the_index_of_a_series_selected_through_an_alias(self) -> None:
        # A Series is filtered along its index, which keeps its column; a frame is filtered along its columns.
        for kind in _ALIAS_KINDS:
            body = _series_source(kind) + "items = [0, 1]\nX = selected.filter(items=items)\n"
            self.walk_body(body, data=_MIXED, labels=_LABELS)
            assert self.fit_property("X", "columns") == ["color"], kind

    def test_rejects_aligning_the_columns_of_a_series_selected_through_an_alias(self) -> None:
        for kind in _ALIAS_KINDS:
            body = _series_source(kind) + "X, aligned_other = selected.align(other)\n"
            self.walk_body(body, data=_MIXED, labels=_LABELS)
            assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


def _series_source(kind: str) -> str:
    """Selects the Series `colors` and `sizes`, and assigns them to `selected` and `other` through an alias of `kind`."""
    source = dedent("""
        colors = data["color"]
        sizes = data["size"]
        y = labels["y"]
        """)
    source += _alias(kind, aliases=dict(selected="colors", other="sizes"))
    return source


def _alias(kind: str, *, aliases: dict[str, str]) -> str:
    """Assigns every value to its alias: one at a time, or all at once in a tuple alias (e.g., `a, b = x, y`)."""
    if kind == "tuple alias":
        statement = f"{', '.join(aliases)} = {', '.join(aliases.values())}\n"
        return statement
    statements = "".join(f"{alias} = {value}\n" for alias, value in aliases.items())
    return statements
