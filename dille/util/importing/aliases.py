"""
Helper module that provides some means to translate internal module names
to their public counterparts. For `example pandas.core.frames.DataFrame`,
which is used internally and cannot be used externally, meaning it should
be transformed to its public counterpart `pandas.DataFrame`.
"""

import importlib
import logging
from collections.abc import Mapping, Sequence
from functools import cache
from types import ModuleType
from typing import Tuple

logger = logging.getLogger(__name__)


class Aliases:
    def __init__(self, package_names: Sequence[str], inclusion_list: Sequence[str]) -> None:
        self.internal_to_public_alias_mapping = _load_alias_mapping(package_names, inclusion_list)
        self.public_aliases = {key: set(value.values()) for key, value in self.internal_to_public_alias_mapping.items()}

    def get_internal_to_public_alias_mapping(self) -> Tuple[Mapping[str, Mapping[str, str]], Mapping[str, set[str]]]:
        return self.internal_to_public_alias_mapping, self.public_aliases

    def try_map_to_public_alias(self, internal_alias: str) -> Tuple[bool, str]:
        """
        Maps the provided internal alias to the public one if
        the mapping is defined, otherwise it returns the internal alias.
        The boolean specifies whether the mapping succeeded.
        """
        module = internal_alias.split(".")[0]
        mapping = self.internal_to_public_alias_mapping
        if module in mapping and internal_alias in mapping[module]:
            public_alias = mapping[module][internal_alias]
            return True, public_alias
        return False, internal_alias

    def is_public_alias(self, alias: str) -> bool:
        """
        Returns true when the alias is in our known list of
        public aliases. If we do not track the passed library,
        we will assume it is the public alias already.
        """
        root = alias.split(".")[0]
        public_aliases = self.public_aliases
        if root not in public_aliases:
            return True
        public_aliases = public_aliases[root]
        is_public = alias in public_aliases
        return is_public

    def map_to_public_alias(
        self, internal_alias: str, raise_on_missing_alias: bool = False, ignore_when_already_public_alias: bool = True
    ) -> str:
        """
        Maps the provided internal alias onto the public one, if there
        exists one, otherwise it returns the internal alias.
        """
        if ignore_when_already_public_alias and self.is_public_alias(internal_alias):
            return internal_alias
        success, public_alias = self.try_map_to_public_alias(internal_alias)
        if raise_on_missing_alias and not success:
            raise KeyError(f"Could not find public alias for internal alias '{internal_alias}'")
        return public_alias

    def find_related_aliases(self, suffix: str) -> Sequence[str]:
        """
        Helper method that tries to find related aliases by
        comparing the provided suffix with the known internal
        and public aliases.
        """
        related_aliases = list()
        mapping = self.internal_to_public_alias_mapping
        for aliases in mapping.values():
            for internal_alias, public_alias in aliases.items():
                if internal_alias.endswith(suffix) or public_alias.endswith(suffix):
                    related_aliases.append(public_alias)
        return related_aliases


@cache
def _extract_public_aliases(module_name: str):
    """Extracts all aliases in a particular module."""
    public_aliases = dict()
    passed_modules = set()

    def __extract_public_aliases(module):
        for attr_name in dir(module):
            if attr_name.startswith("_"):
                continue

            if not hasattr(module, attr_name):
                continue
            attr = getattr(module, attr_name)

            if isinstance(attr, ModuleType):
                if attr.__name__ not in passed_modules and attr.__name__.startswith(module_name):
                    passed_modules.add(attr.__name__)
                    __extract_public_aliases(attr)
                continue
            if not hasattr(attr, "__module__"):
                continue
            internal_mod = attr.__module__
            if not hasattr(attr, "__qualname__"):
                continue
            qualname = attr.__qualname__
            if qualname == "DataFrame":
                pass
            internal_path = f"{internal_mod}.{qualname}"
            public_path = f"{module.__name__}.{attr_name}"
            if internal_path not in public_aliases:
                public_aliases[internal_path] = public_path
            else:
                # NOTE: This assumes the shortest name is the one that's colloquially used.
                # Not sure if that's true.
                if len(public_path) < len(public_aliases[internal_path]):
                    public_aliases[internal_path] = public_path

    module = importlib.import_module(module_name)
    __extract_public_aliases(module)
    return public_aliases


def _load_alias_mapping(package_names: Sequence[str], inclusion_list: Sequence[str]) -> dict[str, dict[str, str]]:
    """
    Loads the modules supported by Dille, extracts their aliases,
    and writes all of that to a JSON file.
    """
    more_full_names = set()
    for full_name in inclusion_list:
        parts = full_name.split(".")
        more_full_names.add(full_name)
        if len(parts) == 1:
            continue
        sub_name = ".".join(parts[:-1])
        more_full_names.add(sub_name)
    package_aliases = dict()
    for package in package_names:
        aliases = _extract_public_aliases(package)
        # Tosses everything we don't use.
        aliases = {key: value for key, value in aliases.items() if key in inclusion_list or value in more_full_names}
        package_aliases[package] = aliases
    total_aliases = sum(len(ali) for ali in package_aliases.values())
    aliases_per_package = ", ".join(f"{name} ({len(value)})" for name, value in package_aliases.items())
    logger.info(f"Loaded {total_aliases} aliases for {len(package_names)} packages: {aliases_per_package}.")
    return package_aliases
