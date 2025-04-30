from collections.abc import Sequence, Mapping
import logging

from dille.rules.rule import Rule
from dille.util.read_only_dict import ReadOnlyDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definitions.definition_loader_per_api_endpoint import DefinitionLoaderPerAPIEndpoint

logger = logging.getLogger(__name__)


class RuleLoader(DefinitionLoaderPerAPIEndpoint):
    def __init__(self, directory_reader: DirectoryReader):
        super().__init__(
            directory_reader,
            definition_type=Rule,
            template_key="template_rules",
            api_key="concrete_rules",
            endpoint_key="rules",
            concrete_key="rules",
        )

    def load_per_api_endpoint(self) -> Mapping[str, Sequence[Rule]]:
        logger.info(
            f"Loading ruleset from '{str(self._directory_reader)}'")
        rules: Sequence[Rule] = super().load()
        rules: Mapping[str, Rule] = super().load_per_api_endpoint()
        rules = ReadOnlyDict(rules)
        return rules
