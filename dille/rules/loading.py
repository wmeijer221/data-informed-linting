from collections.abc import Mapping, Sequence
import logging

from dille.rules.rule import Rule
from dille.util.read_only_dict import ReadOnlyDict
from dille.util.safe_dict import SafeDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definition_loader import DefinitionLoader

logger = logging.getLogger(__name__)

RuleMapping = Mapping[str, Sequence[Rule]]


class RuleLoader(DefinitionLoader):
    def __init__(self, directory_reader: DirectoryReader):
        super().__init__(
            directory_reader,
            Rule,
            template_key="template_rules",
            api_key="concrete_rules",
            endpoint_key="rules",
            concrete_key="rules",
        )

    def load_per_api_endpoint(self):
        logger.info(f"Loading sub-ruleset from '{str(self._directory_reader)}'")
        rules: Sequence[Rule] = super().load()
        rules_per_endpoint = SafeDict(default_value=list)
        for rule in rules:
            key = f"{rule.api}.{rule.endpoint}"
            rules_per_endpoint[key].append(rule)
        rules_per_endpoint = ReadOnlyDict(rules_per_endpoint)
        return rules_per_endpoint
