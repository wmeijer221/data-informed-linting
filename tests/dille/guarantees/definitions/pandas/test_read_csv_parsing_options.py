"""
Specifications of the parsing options of `pandas.read_csv` that the loaders respect when they read the dataset of the
reading call, from which the shadow calculator calculates its properties (PRC-0001).
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from textwrap import dedent

import pytest

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase

_COLUMNS = ["a", "b", "label"]
_HEADER = "a;b;label"
_ROWS = ["1;2;0", "3;4;1", "5;6;0"]


def _write_csv(directory: Path, *, lines: Sequence[str], encoding: str = "utf-8") -> Path:
    path = directory.joinpath("data.csv")
    path.write_text("\n".join(lines) + "\n", encoding=encoding)
    return path


def _reader_script(path: Path, *, arguments: str, assignments: Sequence[str]) -> str:
    """Reads `path` with the arguments of the reading call, after the assignments, and fits a model on the result."""
    source = "import pandas\nimport sklearn.linear_model\n"
    source += "".join(f"{assignment}\n" for assignment in assignments)
    source += dedent(f"""
        X = pandas.read_csv(r"{path}", {arguments})
        y = X["label"]
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit(X, y)
        """)
    return source


class TestCompleteLoaderParsingOptions(FitArgumentTestCase):
    def _walk_reader(self, path: Path, *, arguments: str, assignments: Sequence[str] = tuple()) -> None:
        source = _reader_script(path, arguments=arguments, assignments=assignments)
        self.walk_script(source)

    def test_respects_the_separator(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        for arguments in ['sep=";"', 'delimiter=";"']:
            self._walk_reader(path, arguments=arguments)
            assert self.fit_property("X", "columns") == _COLUMNS, arguments
            assert self.fit_property("X", "row_count") == len(_ROWS), arguments

    def test_assigns_the_column_names_to_a_file_without_a_header(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=_ROWS)
        self._walk_reader(path, arguments='sep=";", names=["a", "b", "label"]')
        assert self.fit_property("X", "columns") == _COLUMNS
        assert self.fit_property("X", "row_count") == len(_ROWS)

    def test_replaces_the_header_with_the_column_names(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=["x;y;z", *_ROWS])
        self._walk_reader(path, arguments='sep=";", header=0, names=["a", "b", "label"]')
        assert self.fit_property("X", "columns") == _COLUMNS
        assert self.fit_property("X", "row_count") == len(_ROWS)

    def test_selects_the_used_columns(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        self._walk_reader(path, arguments='sep=";", usecols=["a", "label"]')
        assert self.fit_property("X", "columns") == ["a", "label"]

    @pytest.mark.parametrize(
        ("arguments", "expected_b"),
        [
            ('sep=";", dtype="string"', "string"),
            ('sep=";", dtype={"a": "string"}', "int64"),
        ],
    )
    def test_respects_literal_dtype(self, tmp_path: Path, arguments: str, expected_b: str):
        path = _write_csv(tmp_path, lines=[_HEADER, "001;2;0", *_ROWS[1:]])
        self._walk_reader(path, arguments=arguments)
        assert self.fit_property("X", "dtype", "a") == "string"
        assert self.fit_property("X", "unique", "a")[0] == "001"
        assert self.fit_property("X", "dtype", "b") == expected_b

    def test_decodes_the_file_with_its_encoding(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=["größe;b;label", *_ROWS], encoding="latin-1")
        self._walk_reader(path, arguments='sep=";", encoding="latin-1"')
        assert self.fit_property("X", "columns") == ["größe", "b", "label"]

    def test_resolves_options_assigned_to_names(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=_ROWS)
        assignments = ['separator = ";"', 'column_names = ["a", "b", "label"]']
        self._walk_reader(path, arguments="sep=separator, names=column_names", assignments=assignments)
        assert self.fit_property("X", "columns") == _COLUMNS

    def test_ignores_unsupported_options_with_a_warning(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        for option in ["skiprows", "chunksize"]:
            caplog.clear()
            self._walk_reader(path, arguments=f'sep=";", {option}=1')
            with caplog.at_level(logging.WARNING):
                columns = self.fit_property("X", "columns")
            # The unsupported option is left out, whereas the supported separator is still respected.
            assert columns == _COLUMNS, option
            assert self.fit_property("X", "row_count") == len(_ROWS), option
            assert f"{option!r}" in caplog.text, option

    def test_ignores_options_that_are_not_literals_with_a_warning(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        self._walk_reader(path, arguments="sep=separator", assignments=['separator = ";" + ""'])
        with caplog.at_level(logging.WARNING):
            columns = self.fit_property("X", "columns")
        # Without the separator, the file is parsed with the default separator, `,`.
        assert columns == [_HEADER]
        assert "'sep'" in caplog.text


class TestSampledLoaderParsingOptions(FitArgumentTestCase):
    CHECKER_KWARGS = dict(config=DatasetApiConflictCheckerConfig(data_backend="sampled_dataset", sample_size=2))

    def test_respects_the_separator(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        source = _reader_script(path, arguments='sep=";"', assignments=tuple())
        self.walk_script(source)
        assert self.fit_property("X", "columns") == _COLUMNS
        assert self.fit_property("X", "row_count") == 2

    def test_respects_literal_dtype(self, tmp_path: Path):
        path = _write_csv(tmp_path, lines=[_HEADER, *_ROWS])
        source = _reader_script(path, arguments='sep=";", dtype={"a": "string"}', assignments=tuple())
        self.walk_script(source)
        assert self.fit_property("X", "dtype", "a") == "string"
        assert self.fit_property("X", "dtype", "b") == "int64"
