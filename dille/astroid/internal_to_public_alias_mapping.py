from collections.abc import Mapping
import json
from pathlib import Path
from typing import Tuple


DEFAULT_ALIAS_MAPPING_PATH = Path(__file__).parent.resolve()\
    .joinpath('resources')\
    .joinpath('internal_to_public_alias_mapping.json')

_internal_to_public_alias_mapping: Mapping | None = None


def reload_internal_to_public_alias_mapping(alias_mapping_path: Path = DEFAULT_ALIAS_MAPPING_PATH):
    """Reloads the global mapping with the provided path."""
    global _internal_to_public_alias_mapping
    with open(alias_mapping_path, 'r') as alias_mapping_file:
        j_data = alias_mapping_file.read()
        _internal_to_public_alias_mapping = json.loads(j_data)


def get_internal_to_public_alias_mapping():
    """
    Loads the global mapping if it wasn't yet,
    and returns the loaded mapping.
    """
    global _internal_to_public_alias_mapping
    if _internal_to_public_alias_mapping is None:
        reload_internal_to_public_alias_mapping()
    return _internal_to_public_alias_mapping


def try_map_to_public_alias(internal_alias: str) -> Tuple[bool, str]:
    """
    Maps the provided internal alias to the public one if
    the mapping is defined, otherwise it returns the internal alias.
    The boolean specifies whether the mapping succeeded.
    """
    _mapping = get_internal_to_public_alias_mapping()
    module = internal_alias.split(".")[0]
    if module in _mapping and internal_alias in _mapping[module]:
        public_alias = _mapping[module][internal_alias]
        return True, public_alias
    return False, internal_alias


def map_to_public_alias(internal_alias: str, raise_on_missing_alias: bool = False) -> str:
    """
    Maps the provided internal alias onto the public one, if there
    exists one, otherwise it returns the internal alias.
    """
    success, alias = try_map_to_public_alias(internal_alias)
    if raise_on_missing_alias and not success:
        raise KeyError(internal_alias)
    return alias
