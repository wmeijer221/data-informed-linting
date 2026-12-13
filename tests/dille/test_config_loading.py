"""
Tests that dille loads its configuration from TOML files as the README describes: from the `[tool.dille]` table of the
`pyproject.toml` in the working directory, or from the file that `DILLE_CONFIG` names.
"""

from pathlib import Path
from textwrap import dedent

import pytest
from pylint.testutils.unittest_linter import UnittestLinter

from dille.base.config_loading import load_config
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig


@pytest.fixture(autouse=True)
def _isolate_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keeps the `DILLE_CONFIG` and the working directory of the test run from deciding which file is loaded."""
    monkeypatch.delenv("DILLE_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)


def test_selects_the_rules_and_guarantees_of_the_pyproject_toml_in_the_working_directory(tmp_path: Path) -> None:
    tmp_path.joinpath("pyproject.toml").write_text(dedent("""
            [project]
            name = "loan-model"

            [tool.dille]
            rule_include_prefixes = ["RFC-"]
            rule_include_tags = ["tosem", "hyperparameter"]
            rule_exclude_tags = ["not implemented", "data"]
            guarantee_include_prefixes = ["PRC-0001"]
            """))

    config = load_config()
    checker = DatasetApiConflictChecker(UnittestLinter(), config=config)

    # A rule must have all included tags, and none of the excluded tags.
    rule_ids = sorted(rule.id for rule in checker.state.rule_registry.all())
    assert rule_ids == ["RFC-0017", "RFC-0104", "RFC-0110"]
    guarantee_ids = [guarantee.id for guarantee in checker.state.guarantee_registry.all()]
    assert guarantee_ids == ["PRC-0001"]


def test_loads_write_safe_error_logs_from_the_pyproject_toml(tmp_path: Path) -> None:
    tmp_path.joinpath("pyproject.toml").write_text("[tool.dille]\nwrite_safe_error_logs = true\n")

    config = load_config()

    assert config.write_safe_error_logs is True


def test_loads_the_file_paths_of_the_pyproject_toml_as_paths(tmp_path: Path) -> None:
    tmp_path.joinpath("pyproject.toml").write_text(dedent("""
            [tool.dille]
            global_precomputed_output_file_path = "properties/global.pickle"
            global_precomputed_input_file_path = "properties/global.pickle"
            invocation_counts_output_file_path = "counts.json"
            """))

    config = load_config()

    # The writers call `Path` methods on them, such as `parent`.
    assert config.global_precomputed_output_file_path == Path("properties/global.pickle")
    assert config.global_precomputed_input_file_path == Path("properties/global.pickle")
    assert config.invocation_counts_output_file_path == Path("counts.json")


@pytest.mark.parametrize("table", ["[tool.dille]", "[dille]"])
def test_loads_the_file_named_by_dille_config_instead_of_the_pyproject_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, table: str
) -> None:
    tmp_path.joinpath("pyproject.toml").write_text('[tool.dille]\nrule_include_prefixes = ["RFC-0201"]\n')
    config_path = tmp_path.joinpath("configs", "dille.toml")
    config_path.parent.mkdir()
    config_path.write_text(f'{table}\nrule_include_prefixes = ["RFC-0102"]\n')
    monkeypatch.setenv("DILLE_CONFIG", str(config_path))

    config = load_config()

    assert list(config.rule_include_prefixes) == ["RFC-0102"]


@pytest.mark.parametrize(
    "pyproject_toml",
    [None, '[project]\nname = "loan-model"\n', "[tool.black]\nline-length = 128\n"],
    ids=["without a pyproject.toml", "without a tool table", "without a dille table"],
)
def test_uses_the_default_settings_without_a_dille_table(tmp_path: Path, pyproject_toml: str | None) -> None:
    if pyproject_toml is not None:
        tmp_path.joinpath("pyproject.toml").write_text(pyproject_toml)

    config = load_config()

    assert config == DatasetApiConflictCheckerConfig()
