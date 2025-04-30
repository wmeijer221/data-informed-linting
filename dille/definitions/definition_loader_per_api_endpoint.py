from collections.abc import Sequence, Mapping
from typing import TypeVar

from dille.definitions.definition_loader import DefinitionLoader, TDefinition
from dille.util.safe_dict import SafeDict


class DefinitionLoaderPerAPIEndpoint(DefinitionLoader):

    def load_per_api_endpoint(self) -> Mapping[str, Sequence[TDefinition]]:
        rules: Sequence[TDefinition] = super().load()
        rules_per_endpoint = SafeDict(default_value=list)
        for rule in rules:
            # TODO: This makes an assumption about the format.
            # We should probably replace this with a tuple and resolve the
            # language specific format issue at the AST parsing level.
            key = f"{rule.api}.{rule.endpoint}"
            rules_per_endpoint[key].append(rule)
        rules_per_endpoint = dict(rules_per_endpoint)
        return rules_per_endpoint
