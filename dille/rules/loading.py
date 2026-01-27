from collections.abc import Sequence, Mapping

from dille.rules.rule import BasicRule, Rule, rule_factory
from dille.util.dicts.read_only_dict import ReadOnlyDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definitions.definition_loader_per_api_endpoint import DefinitionLoaderPerAPIEndpoint


class RuleLoader(DefinitionLoaderPerAPIEndpoint):
    def __init__(self, directory_reader: DirectoryReader, load_depricated: bool = True):
        super().__init__(
            directory_reader,
            definition_factory=rule_factory,
            definition_type=BasicRule,
            load_depricated=load_depricated,
            template_key="template_rules",
            api_key="concrete_rules",
            endpoint_key="rules",
            concrete_key="rules",
        )

    def load_per_api_endpoint(self) -> Mapping[str, Sequence[Rule]]:
        rules: Mapping[str, Rule] = super().load_per_api_endpoint()
        rules = ReadOnlyDict(rules)
        return rules
