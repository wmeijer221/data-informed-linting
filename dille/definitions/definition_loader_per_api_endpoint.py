from collections.abc import Sequence, Mapping
import logging

from dille.definitions.definition_loader import DefinitionLoader, TDefinition
from dille.util.safe_dict import SafeDict


logger = logging.getLogger(__name__)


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
        logger.info(
            f"{self.__class__} loaded definitions for {len(rules_per_endpoint)} endpoints.")
        return rules_per_endpoint
