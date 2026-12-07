import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import toml

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig

_logger = logging.getLogger(__name__)


_CONFIG_PATH_ENV_KEY = "DILLE_CONFIG"
_DEFAULT_CONFIG_PATH = "./pyproject.toml"


def load_config(
    preloaded_config: Mapping[str, Any] | None = None, config_path: str | None = None
) -> DatasetApiConflictCheckerConfig:
    """
    Builds a new config by using the preloaded_config if present. If it is not,
    we load a config from either the specified config_path, the config path specified
    in the environment variables, or the default config path location. If none are
    specified, we use default settings. Using these, we build a
    DatasetApiConflictCheckerConfig object.
    """
    if preloaded_config is None:
        preloaded_config = _load_config_from_file_with_default(config_path)
    config = DatasetApiConflictCheckerConfig.from_dict(preloaded_config)
    _logger.info(f"{config=}")
    return config


def _load_config_from_file_with_default(config_path: str | None) -> Mapping[str, Any]:
    """
    Loads default config from a pre-specified file if specified,
    otherwise, it loads it from the default path.
    """
    if config_path is None:
        config_path = os.getenv(_CONFIG_PATH_ENV_KEY, _DEFAULT_CONFIG_PATH)

    config_path_ = Path(config_path).absolute()
    _logger.info(f"{config_path=}")

    loaded_config = _load_config_from_file(config_path_)
    return loaded_config


def _load_config_from_file(path: Path) -> Mapping[str, Any]:
    """
    Loads the config from the file's `[tool.dille]` table, as used in a `pyproject.toml`, or otherwise from its
    top-level `[dille]` table, as used in a file of its own.
    """
    if not path.exists():
        # Without a config file, the default settings are used.
        return dict()

    config = toml.load(path)
    if "tool" in config and "dille" in config["tool"]:
        loaded_config = config["tool"]["dille"]
    elif "dille" in config:
        loaded_config = config["dille"]
    else:
        # A file without a table for dille, such as the `pyproject.toml` of a project that doesn't configure dille,
        # leaves the default settings in place.
        return dict()

    _logger.info(f"Loading properties from file: '{path}'.")

    return loaded_config
