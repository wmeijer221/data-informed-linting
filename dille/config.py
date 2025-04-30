from collections.abc import Mapping
from copy import deepcopy
from enum import Enum
import json
import logging
from pathlib import Path
import os
from typing import Any

import toml

from dille.util.read_only_dict import ReadOnlyDict, to_read_only_dict


_logger = logging.getLogger(__name__)


# TODO: Make this whole thing compatible with pylint's 'options':
# https://pylint.pycqa.org/en/stable/development_guide/how_tos/custom_checkers.html#writing-an-ast-checker
class ConfigKeys(Enum):
    # Product config
    DataBackend = "data_backend"
    SaveFinalDataState = "save_final_data_state"
    StoreIntermediaryResults = "store_intermediary_results"

    # Statistic configs
    SampleSize = "sample_size"
    PValue = "p_value"

    # Paths
    DataStateStoragePath = "data_state_storage_path"
    PrecomputedPropertyPath = "precomputed_properties_path"
    RuleDefinitionPath = "rule_definition_path"
    GuaranteeDefinitionPath = "guarantee_definition_path"


_CONFIG_PATH_ENV_KEY = "DILLE_CONFIG"
_DEFAULT_CONFIG_PATH = "./pyproject.toml"

# TODO: move this to some toml file, not in python.
_DEFAULT_CONFIG = {
    ConfigKeys.DataBackend.value: "rapid_csv",
    ConfigKeys.SaveFinalDataState.value: False,
    ConfigKeys.StoreIntermediaryResults.value: False,
    ConfigKeys.SampleSize.value: 400,
    ConfigKeys.PValue.value: 0.05,
    ConfigKeys.DataStateStoragePath.value: Path("data").joinpath("state_storage").__str__(),
    ConfigKeys.PrecomputedPropertyPath.value: "precomputed_properties.json",
    ConfigKeys.RuleDefinitionPath.value: Path(__file__).parent.joinpath("rules").joinpath("definitions").__str__(),
    ConfigKeys.GuaranteeDefinitionPath.value: Path(__file__)
    .parent.joinpath("guarantees")
    .joinpath("definitions")
    .__str__(),
}

_config: ReadOnlyDict[str, Any] | None = None


class AlreadyInitializedError(Exception):
    pass


def initialize(
    preloaded_config: Mapping[str, Any] | None = None, config_path: str | None = None, force_reload: bool = False
):
    global _config

    if _config is not None and not force_reload:
        raise AlreadyInitializedError("Trying to initialize dille for a second time.")

    if preloaded_config is None:
        if config_path is None:
            config_path = os.getenv(_CONFIG_PATH_ENV_KEY, _DEFAULT_CONFIG_PATH)

        config_path = Path(config_path).absolute()
        _logger.info(f"{config_path=}")

        loaded_config = load_config_from_file(config_path)
    else:
        loaded_config = preloaded_config

    config = deepcopy(_DEFAULT_CONFIG)
    __overwrite_config(config, loaded_config)

    _logger.info(f"{json.dumps(config)=}")
    _config = to_read_only_dict(config)


def load_config_from_file(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return _DEFAULT_CONFIG

    config = toml.load(path)
    if "dille" in config:
        loaded_config = config["dille"]
    if "tool" in config and "dille" in config["tool"]:
        loaded_config = config["tool"]["dille"]
    else:
        return _DEFAULT_CONFIG

    _logger.info(f"Loading proprties from file: '{path}'.")

    return loaded_config


def get_config() -> ReadOnlyDict[str, Any]:
    if _config is None:
        raise RuntimeError("Trying to access dille configuration while it has not been loaded yet.")
    return _config


def get_setting(key: ConfigKeys) -> Any:
    config = get_config()
    value = config[key.value]
    return value


def __overwrite_config(target: Mapping, source: Mapping):
    for key, value in source.items():
        if key not in target:
            raise KeyError(f"Key '{key}' is not a valid dille config setting.")
        if isinstance(value, Mapping) != isinstance(target[key], Mapping):
            raise ValueError(f"Cannot load config {key} as source and target are not both dictionaries.")
        elif isinstance(value, Mapping) and isinstance(target[key], Mapping):
            __overwrite_config(target[key], value)
        else:
            target[key] = value


def raiseIllegalConfigValueError(key: ConfigKeys):
    raise ValueError(f"Illegal configuratoin value '{str(key)}'.")
