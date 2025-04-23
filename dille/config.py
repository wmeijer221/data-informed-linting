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
    DataBackend = "data_backend"
    SampleSize = "sample_size"
    PValue = "p_value"


_CONFIG_PATH_ENV_KEY = "DILLE_CONFIG"
_DEFAULT_CONFIG_PATH = "./.dille_config"

# TODO: move this to some toml file, not in python.
_DEFAULT_CONFIG = {
    ConfigKeys.DataBackend.value: "rapid_csv",
    ConfigKeys.SampleSize.value: 385,
    ConfigKeys.PValue.value: 0.05,
}
_config: ReadOnlyDict[str, Any] | None = None


def initialize():
    global _config
    if _config is not None:
        raise RuntimeError("Trying to initialize dille for a second time.")

    config_path = os.getenv(_CONFIG_PATH_ENV_KEY, _DEFAULT_CONFIG_PATH)
    config_path = Path(config_path).absolute()
    _logger.info(f"{config_path=}")

    loaded_config = load_config_from_file(config_path)
    _logger.info(f"{json.dumps(loaded_config)=}")
    _config = to_read_only_dict(loaded_config)


def load_config_from_file(path: Path) -> Mapping[str, Any]:
    if not os.path.exists(path):
        return _DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as config_file:
        config_data = config_file.read()
    return load_config_from_str(config_data)


def load_config_from_str(config_str: str) -> Mapping[str, Any]:
    config = deepcopy(_DEFAULT_CONFIG)
    overwrites = toml.loads(config_str)
    __overwrite_config(config, overwrites)
    return config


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
