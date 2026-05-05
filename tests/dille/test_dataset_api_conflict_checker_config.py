from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig


def test_to_dict():
    # Arrange
    config = DatasetApiConflictCheckerConfig(
        data_backend="rapid_csv",
        sample_size=100,
        p_value=0.1,
        create_precomputed_files_on_close=True,
        fail_rules_on_dille_exception=True,
    )

    # Act
    config_dict = config.to_dict()

    print(config_dict)

    # Assert
    assert config_dict["data_backend"] == "rapid_csv"
    assert config_dict["sample_size"] == 100
    assert config_dict["p_value"] == 0.1
    assert config_dict["create_precomputed_files_on_close"] is True
    assert config_dict["fail_rules_on_dille_exception"] is True

    paths = [
        "global_precomputed_output_file_path",
        "global_precomputed_input_file_path",
        "rule_definition_path",
        "guarantee_definition_path",
    ]
    for p in paths:
        assert p in config_dict, f"{p} is missing from dict"
        assert isinstance(config_dict[p], (str | None)), f"{p} is not a string or None"
