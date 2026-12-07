from pathlib import Path

import pytest
from pylint.testutils.unittest_linter import UnittestLinter

import dille.exceptions.safe as safe
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.exceptions.dille_exception import DilleException
from dille.util.dille_file_names import dille_file_name


def test_to_dict():
    # Arrange
    config = DatasetApiConflictCheckerConfig(
        data_backend="sampled_dataset",
        sample_size=100,
        create_precomputed_files_on_close=True,
    )

    # Act
    config_dict = config.to_dict()

    print(config_dict)

    # Assert
    assert config_dict["data_backend"] == "sampled_dataset"
    assert config_dict["sample_size"] == 100
    assert config_dict["create_precomputed_files_on_close"] is True

    paths = ["global_precomputed_output_file_path", "global_precomputed_input_file_path"]
    for p in paths:
        assert p in config_dict, f"{p} is missing from dict"
        assert isinstance(config_dict[p], (str | None)), f"{p} is not a string or None"


def test_rapid_csv_backend_is_not_supported():
    with pytest.raises(DilleException, match="Invalid data_backend: rapid_csv"):
        DatasetApiConflictCheckerConfig(data_backend="rapid_csv")  # type: ignore[arg-type]


def test_registry_filters_are_configurable_lists():
    config = DatasetApiConflictCheckerConfig(
        rule_include_prefixes=("RFC-0102",),
        rule_include_tags=("data",),
        rule_exclude_tags=("not implemented", "deprecated"),
        guarantee_include_prefixes=("PRC-0001",),
        guarantee_exclude_tags=("not implemented", "deprecated"),
    )

    checker = DatasetApiConflictChecker(UnittestLinter(), config=config)

    assert [rule.id for rule in checker._state.rule_registry.all()] == ["RFC-0102"]
    assert [guarantee.id for guarantee in checker._state.guarantee_registry.all()] == ["PRC-0001"]
    assert config.to_dict()["rule_include_prefixes"] == ("RFC-0102",)
    assert config.to_dict()["guarantee_exclude_tags"] == ("not implemented", "deprecated")


def test_default_filters_exclude_unimplemented_entries():
    config = DatasetApiConflictCheckerConfig()

    assert config.rule_include_prefixes == tuple()
    assert config.rule_include_tags == tuple()
    assert config.rule_exclude_tags == ("not implemented",)
    assert config.guarantee_include_prefixes == tuple()
    assert config.guarantee_include_tags == tuple()
    assert config.guarantee_exclude_tags == ("not implemented",)


def test_disables_writing_safe_error_logs_by_default():
    config = DatasetApiConflictCheckerConfig()

    assert config.write_safe_error_logs is False


@pytest.mark.parametrize("write_safe_error_logs", [True, False])
def test_checker_applies_write_safe_error_logs(monkeypatch: pytest.MonkeyPatch, write_safe_error_logs: bool):
    # Restores the global `safe` state after the test.
    monkeypatch.setitem(safe._SHARED_SAFETY_STATE, "write_error_log", not write_safe_error_logs)
    config = DatasetApiConflictCheckerConfig(write_safe_error_logs=write_safe_error_logs)

    DatasetApiConflictChecker(UnittestLinter(), config=config)

    assert safe.get_write_error_log() is write_safe_error_logs


def test_formats_the_default_file_names_as_dille_file_names() -> None:
    config = DatasetApiConflictCheckerConfig()

    assert config.global_precomputed_output_file_path is not None
    assert config.global_precomputed_output_file_path.name == dille_file_name("precomputed_global.pickle")
    expected_local_format = dille_file_name("precomputed_{file_name}.pickle", hidden=True)
    assert config.local_precomputed_properties_file_name_format == expected_local_format
    assert config.invocation_counts_output_file_path == Path(dille_file_name("invocation_counts.json"))


def test_uses_the_file_names_specified_in_the_config_as_they_are() -> None:
    config = DatasetApiConflictCheckerConfig.from_dict(
        dict(
            global_precomputed_output_file_path=Path("properties/global.pickle"),
            local_precomputed_properties_file_name_format="{file_name}.properties.pickle",
            invocation_counts_output_file_path="counts.json",
        )
    )

    assert config.global_precomputed_output_file_path == Path("properties/global.pickle")
    assert config.local_precomputed_properties_file_name_format == "{file_name}.properties.pickle"
    assert config.invocation_counts_output_file_path == Path("counts.json")
