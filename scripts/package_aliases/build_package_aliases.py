from collections.abc import Sequence
import importlib
import itertools
import json
import logging
import os
from pathlib import Path

from dille.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.definitions.definition import Definition
from dille.guarantees.loading import GuaranteeLoader
from dille.rules.loading import RuleLoader
from dille.astroid.internal_to_public_alias_mapping import DEFAULT_ALIAS_MAPPING_PATH
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files

logger = logging.getLogger(__name__)

# TODO: integrate all of this with Dille itself (instead of a script)?
# Then it could be generated on the fly (which would be easier if you're)
# importing custom files.


def get_supported_modules():
    """Gets all module names that are supported by Dille."""
    default_config = DatasetApiConflictCheckerConfig()
    g_loader = GuaranteeLoader(
        JsonDirectoryReader(
            root=default_config.guarantee_definition_path,
            is_nested=True,
            path_filter=filter_underscored_files
        )
    )
    guarantees = g_loader.load()
    r_loader = RuleLoader(
        JsonDirectoryReader(
            root=default_config.rule_definition_path,
            is_nested=True,
            path_filter=filter_underscored_files
        )
    )
    rules = r_loader.load()
    definitions: Sequence[Definition] = itertools.chain(guarantees, rules)
    modules = {definition.api.split(".")[0] for definition in definitions}
    return modules


def extract_public_aliases(module_name: str):
    """Extracts all aliases in a particular module."""
    public_aliases = dict()
    module = importlib.import_module(module_name)

    for attr_name in dir(module):
        if attr_name.startswith("_"):
            continue

        try:
            attr = getattr(module, attr_name)
        except Exception:
            continue

        try:
            internal_mod = attr.__module__
            qualname = attr.__qualname__
            internal_path = f"{internal_mod}.{qualname}"
            public_path = f"{module_name}.{attr_name}"
            public_aliases[internal_path] = public_path
        except AttributeError:
            continue
    return public_aliases


def build_module_aliases_file(output_path: Path):
    """
    Loads the modules supported by Dille, extracts their aliases,
    and writes all of that to a JSON file.
    """
    packages = get_supported_modules()
    logger.info(f'Loaded {len(packages)} packages: {packages}')
    package_aliases = dict()
    for package in packages:
        aliases = extract_public_aliases(package)
        package_aliases[package] = aliases
        logger.info(f'Loaded {len(aliases)} aliases for {package}: {aliases}')
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, 'w+') as output_file:
        j_data = json.dumps(package_aliases, indent=4)
        output_file.write(j_data)


def build_module_aliases():
    """
    Does the same as `build_module_aliases_file`
    but uses the default output path.
    """
    output_path = DEFAULT_ALIAS_MAPPING_PATH
    logger.info(f'{output_path=}')
    build_module_aliases_file(output_path=output_path)


if __name__ == "__main__":
    build_module_aliases()
