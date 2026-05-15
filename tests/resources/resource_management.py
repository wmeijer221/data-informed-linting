from collections.abc import Mapping, Sequence, Callable
from dataclasses import dataclass
import importlib
import inspect
import logging
import os
from pathlib import Path
import pkgutil
import shutil

import astroid
import astroid.nodes as nodes

from tests.resources.data_generators.data_generator_decorator import (
    IS_GENERATOR_FLAG,
    GENERATOR_DATASET_NAME,
    GENERATOR_DATASET_FILE_NAME,
)

logger = logging.getLogger(__name__)

# TODO: Replace all this "raw" data generation with precomputed files, and test using those.
# As long as we can show that behaviour is equivalent between raw data and precomputed files,
# the output should be the same, while the runtime performance is significantly better.

DEFAULT_GENERATOR_PACKAGE = "tests.resources.data_generators"
DEFAULT_RESOURCE_DIRECTORY = Path(__file__).parent.absolute()
DEFAULT_GENERATED_DATASET_DIRECTORY = DEFAULT_RESOURCE_DIRECTORY.joinpath("data")
DEFAULT_TEST_SCRIPT_DIRECTORY = DEFAULT_RESOURCE_DIRECTORY.joinpath("scripts")
DEFAULT_PRECOMPUTED_DIRECTORY = DEFAULT_RESOURCE_DIRECTORY.joinpath("precomputed_properties")


_GENERATORS: Mapping[str, "DataGenerator"] | None = None


class DataGeneratorException(Exception):
    """Custom exception for generator errors."""


@dataclass(frozen=True)
class DataGenerator:
    """Data object to trace different data generators and their datasets."""

    name: str
    file_path: Path
    generator_function: Callable[[Path], object]


def _load_data_generators(subpackage_name: str, file_root: Path) -> dict[str, str]:
    """Loads all data generator methods."""
    subpackage = importlib.import_module(subpackage_name)
    subpackage_path = subpackage.__path__

    generators = dict()
    for module_info in pkgutil.iter_modules(subpackage_path):
        module_name = f"{subpackage_name}.{module_info.name}"
        module = importlib.import_module(module_name)

        for _, func in inspect.getmembers(module, inspect.isfunction):
            is_imported = inspect.getmodule(func) != module
            if is_imported:
                continue

            # Loads all functions that are decorated with the `is_data_generator` decorator.
            # The default is false.
            is_generator = getattr(func, IS_GENERATOR_FLAG, False)
            if not is_generator:
                continue

            # Handles new generator method.
            name = getattr(func, GENERATOR_DATASET_NAME)
            dataset_name = getattr(func, GENERATOR_DATASET_FILE_NAME)
            dataset_path = file_root.joinpath(dataset_name)
            entry = DataGenerator(name, dataset_path, func)

            if entry.name in generators:
                raise ValueError(f"Duplicate data generator name: '{entry.name}'")

            generators[entry.name] = entry

    return generators


def _load_singleton_generators(generator_package: str, dataset_directory: Path) -> dict[str, DataGenerator]:
    global _GENERATORS
    if _GENERATORS is None:

        # TODO: We probably don't want to purge this every time; only when the generator code changed.
        if dataset_directory.exists() and dataset_directory.is_dir():
            shutil.rmtree(dataset_directory)

        logger.info(f"Initializing data generators with {generator_package=}, {dataset_directory=}")
        _GENERATORS = _load_data_generators(generator_package, dataset_directory)
        logger.info(f"Loaded {len(_GENERATORS)} data generators.")
    return _GENERATORS


def _soft_generate_dataset(generator: DataGenerator):
    """Generates a dataset if it doesn't already exist."""
    if generator.file_path.exists():
        return

    logger.info(f"Generating dataset {generator}")
    # TODO: These functions have a bunch of parameters that use defaults.
    # We don't account for these, but might want to in the future? idk.

    os.makedirs(generator.file_path.parent, exist_ok=True)

    try:
        _ = generator.generator_function(output_path=generator.file_path)
    except Exception as ex:
        logger.error(f"Failed to generate dataset {generator}: {ex}")
        raise DataGeneratorException(ex)


def get_dataset_path(
    dataset_key: str,
    generator_package: str = DEFAULT_GENERATOR_PACKAGE,
    dataset_directory: Path = DEFAULT_GENERATED_DATASET_DIRECTORY,
) -> Path:
    generators = _load_singleton_generators(generator_package, dataset_directory)

    generator = generators[dataset_key]
    _soft_generate_dataset(generator)

    return generator.file_path


def load_data_based_script(
    script_key: str,
    dataset_keys: Sequence[str] | Mapping[str, str],
    generator_package: str = DEFAULT_GENERATOR_PACKAGE,
    dataset_directory: Path = DEFAULT_GENERATED_DATASET_DIRECTORY,
    script_directory: Path = DEFAULT_TEST_SCRIPT_DIRECTORY,
) -> str:
    """
    Load a script that references configurable dataset paths.

    This function retrieves a script template identified by `script_key` and replaces
    placeholders within the script (e.g., `{DATASET_PATH}`) with actual paths to
    generated datasets. The dataset paths are resolved based on the provided dataset
    keys and the output directory where the datasets are stored.

    Parameters
    ----------
    script_key : str
        A unique identifier for the script to load. This typically maps to a filename
        or a template script within the `script_directory`.

    dataset_keys : Sequence[str] | Mapping[str, str]
        A list or mapping of dataset identifiers.
        - If a sequence is provided, each dataset key is assumed to map to `data_path_{i}`
        where i is the index of the dataset in the sequence.
        - If a mapping is provided, it maps logical names used in the script template
          to actual dataset keys (i.e., `{placeholder}` → `dataset_key`).

    generator_package : str, optional
        The import path to the package containing the dataset generators.
        Defaults to `DEFAULT_GENERATOR_PACKAGE`.

    dataset_directory : Path, optional
        The root directory where the generated datasets are stored.
        Defaults to `DEFAULT_GENERATED_DATASET_DIRECTORY`.

    script_directory : Path, optional
        The directory where template scripts are stored.
        Defaults to `DEFAULT_TEST_SCRIPT_DIRECTORY`.

    Returns
    -------
    str
        A string containing the fully loaded and processed script with all dataset
        placeholders replaced with real file paths.
    """
    generators = _load_singleton_generators(generator_package, dataset_directory)

    script_path = script_directory.joinpath(script_key).with_suffix(".py")
    # Some basic validation.
    if not script_path.exists():
        raise FileNotFoundError(f"Script path '{script_path}' does not exist.")
    for key in dataset_keys:
        if key not in generators:
            raise ValueError(f"Dataset key '{key}' does not exist in the generators.")

    dataset_generators = [generators[key] for key in dataset_keys]

    # Generates datasets if they don't exist yet.
    for generator in dataset_generators:
        _soft_generate_dataset(generator)

    # Standardizes and formats dataset specifications.
    if not isinstance(dataset_keys, Mapping):
        dataset_keys = {f"data_path_{i}": generator.file_path for i, generator in enumerate(dataset_generators)}
    dataset_keys = {key: str(value) for key, value in dataset_keys.items()}

    # Formats the script with the right data paths.
    with open(script_path, "r", encoding="utf-8") as script_file:
        script = script_file.read()
    formatted_script = script.format(**dataset_keys)

    return formatted_script, script_path


def load_data_based_script_as_ast(script_key: str, dataset_keys: Sequence[str] | Mapping[str, str], /) -> nodes.Module:
    # NOTE: This method's parameters are positional-only because our bulk tests depend on them being positional.
    script, script_path = load_data_based_script(script_key, dataset_keys)
    body = astroid.parse(script, module_name=script_key, path=str(script_path))
    return body


def load_data_based_script_as_ast_body(
    script_key: str, dataset_keys: Sequence[str] | Mapping[str, str]
) -> Sequence[nodes.NodeNG]:
    """
    Load a script that references configurable dataset paths.
    Wrapper function of `load_data_based_script`.

    This function retrieves a script template identified by `script_key` and replaces
    placeholders within the script (e.g., `{DATASET_PATH}`) with actual paths to
    generated datasets. The dataset paths are resolved based on the provided dataset
    keys and the output directory where the datasets are stored.

    Parameters
    ----------
    script_key : str
        A unique identifier for the script to load. This typically maps to a filename
        or a template script within the `script_directory`.

    dataset_keys : Sequence[str] | Mapping[str, str]
        A list or mapping of dataset identifiers.
        - If a sequence is provided, each dataset key is assumed to map to `data_path_{i}`
        where i is the index of the dataset in the sequence.
        - If a mapping is provided, it maps logical names used in the script template
          to actual dataset keys (i.e., `{placeholder}` → `dataset_key`).

    generator_package : str, optional
        The import path to the package containing the dataset generators.
        Defaults to `DEFAULT_GENERATOR_PACKAGE`.

    dataset_directory : Path, optional
        The root directory where the generated datasets are stored.
        Defaults to `DEFAULT_GENERATED_DATASET_DIRECTORY`.

    script_directory : Path, optional
        The directory where template scripts are stored.
        Defaults to `DEFAULT_TEST_SCRIPT_DIRECTORY`.

    Returns
    -------
    astroid.nodes.NodeNG
        The body of the parsed script as an AST (Abstract Syntax Tree).
    """
    script, script_path = load_data_based_script(script_key, dataset_keys)
    ast = astroid.parse(script, module_name=script_key, path=str(script_path))
    body = ast.body
    return body


def get_precomputed_path(precomputed_key: str, dataset_directory: Path = DEFAULT_PRECOMPUTED_DIRECTORY) -> Path:
    return dataset_directory.joinpath(precomputed_key).with_suffix(".json")
