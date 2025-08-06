from collections.abc import Sequence
import importlib
import itertools
import json
import logging
import os
from pathlib import Path
from types import ModuleType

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
    definitions: Sequence[Definition] = list(
        itertools.chain(guarantees, rules))
    modules = {definition.api.split(".")[0] for definition in definitions}
    full_modules = {
        f'{definition.api}.{definition.endpoint}' for definition in definitions}
    return modules, full_modules


def extract_public_aliases(module_name: str):
    """Extracts all aliases in a particular module."""
    public_aliases = dict()
    passed_modules = set()

    def _extract_public_aliases(module):
        for attr_name in dir(module):
            if attr_name.startswith("_"):
                continue

            try:
                attr = getattr(module, attr_name)
            except Exception:
                continue

            if isinstance(attr, ModuleType):
                if attr.__name__ not in passed_modules and attr.__name__.startswith(module_name):
                    passed_modules.add(attr.__name__)
                    _extract_public_aliases(attr)
                continue
            try:
                internal_mod = attr.__module__
                qualname = attr.__qualname__
                if qualname == "DataFrame":
                    pass
                internal_path = f"{internal_mod}.{qualname}"
                public_path = f"{module.__name__}.{attr_name}"
                if internal_path not in public_aliases:
                    public_aliases[internal_path] = public_path
                else:
                    # NOTE: This assumes the shortest name is the one that's collquially used.
                    # Not sure if that's true.
                    if len(public_path) < len(public_aliases[internal_path]):
                        public_aliases[internal_path] = public_path
            except AttributeError:
                continue

    module = importlib.import_module(module_name)
    _extract_public_aliases(module)
    return public_aliases


def build_module_aliases_file(output_path: Path):
    """
    Loads the modules supported by Dille, extracts their aliases,
    and writes all of that to a JSON file.
    """
    packages, full_names = get_supported_modules()
    more_full_names = set()
    for full_name in full_names:
        parts = full_name.split(".")
        more_full_names.add(full_name)
        if len(parts) == 1:
            continue
        sub_name = ".".join(parts[:-1])
        more_full_names.add(sub_name)
    logger.info(f'Loaded {len(packages)} packages: {packages}')
    package_aliases = dict()
    for package in packages:
        aliases = extract_public_aliases(package)
        # Tosses everything we don't use in Dille rules/guarantees.
        aliases = {key: value for key, value in aliases.items()
                   if key in full_names or value in more_full_names}
        package_aliases[package] = aliases
        logger.info(f'Loaded {len(aliases)} aliases for {package}')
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
