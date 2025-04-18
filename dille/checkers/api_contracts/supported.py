from collections.abc import Mapping, Sequence
import io
import json
import logging
from pathlib import Path

from dille.checkers.api_contracts.rule import Rule
from dille.util.read_only_dict import ReadOnlyDict
from dille.util.safe_dict import SafeDict

logger = logging.getLogger(__name__)

RuleMapping = Mapping[str, Sequence[Rule]]


__DEFAULT_ROOT = Path(__file__).parent.absolute().joinpath("ruleset")
__SUPPORTED: RuleMapping | None = None


class RuleLoader:
    """
    Loads the ruleset from the given directory and resolves inheriting rules.
    """

    def __init__(self, root: Path):
        self.__root = root
        self._id_to_rule_mapping = dict()
        self._inheriting_rules = list()
        self._supported = SafeDict(default_value=list)

    def load(self) -> Sequence[Sequence[Rule | Mapping]]:
        if not (self.__root.exists() and self.__root.is_dir()):
            raise NotADirectoryError(
                f"Cannot find ruleset directory: {self.__root}")

        logger.info(f"Loading ruleset from '{str(self.__root)}'")

        concrete_rules, template_rules = self.__load_rules_from_directory()

        logger.info(
            f"Loaded {len(concrete_rules)} rules from {len(self._supported)} APIs")

        return concrete_rules, template_rules

    def __load_rules_from_directory(self):
        template_rules = list()
        concrete_rules = list()
        for file in self.__root.iterdir():
            if not (file.is_file() and file.suffix == ".json"):
                continue
            logger.info(f"Loading sub-ruleset from '{str(file)}'")
            with open(file, "r", encoding="utf-8") as json_file:
                temp, conc = self.__load_rules_from_file(json_file)
            template_rules.extend(temp)
            concrete_rules.extend(conc)

        return concrete_rules, template_rules

    def __load_rules_from_file(self, file_path: io.TextIOWrapper):
        """Loads new rules from a single file."""
        json_rules = json.load(file_path)

        if not isinstance(json_rules, Mapping):
            raise ValueError(f"Expected Mapping but found {type(json_rules)}")

        template_key = "template_rules"
        if template_key in json_rules:
            template_rules = self.__load_template_rules(
                json_rules[template_key])
            template_rules = {rule['id']: rule for rule in template_rules}
        else:
            template_rules = dict()

        concrete_key = "concrete_rules"
        if concrete_key in json_rules:
            concrete_rules = self.__load_concrete_rules(
                json_rules[concrete_key], template_rules)
        else:
            concrete_rules = []

        return template_rules, concrete_rules

    def __load_template_rules(self, template_rules: Sequence[Mapping]):
        loaded_template_rules = list()
        for template in template_rules:
            globals = {key: value for key, value in template.items()
                       if key != 'rules'}

            for template_rule in template['rules']:
                # Sets globals, if any.
                template_rule.update(globals)
                loaded_template_rules.append(template_rule)

        return loaded_template_rules

    def __load_concrete_rules(
        self,
        raw_api_rules: Sequence[Mapping],
        template_rules: Mapping[str, Mapping] | None = None
    ):
        if template_rules is None:
            template_rules = dict()

        parsed_api_rules = list()
        for api in raw_api_rules:
            api_params = {key: value for key, value in api.items()
                          if key != 'rules'}

            for endpoint in api['rules']:
                endpoint_params = {key: value for key,
                                   value in endpoint.items() if key != "rules"}

                for rule_params in endpoint['rules']:

                    # Sets inherited properties, if any.
                    if 'inherits' in rule_params:
                        parent = rule_params['inherits']
                        if parent not in template_rules:
                            raise ValueError(
                                f"Cannot resolve parent rule: {parent}")
                        template_params = template_rules[parent]
                        template_params.update(rule_params)
                        rule_params = template_params
                        del rule_params['inherits']

                    rule_params.update(api_params)
                    rule_params.update(endpoint_params)

                    rule = Rule(**rule_params)
                    parsed_api_rules.append(rule)

        return parsed_api_rules


def get_supported_contracts(force_reload: bool = False, root: Path = __DEFAULT_ROOT) -> RuleMapping:
    global __SUPPORTED
    if __SUPPORTED is None or force_reload:
        logger.info("Reloading contracts")
        loader = RuleLoader(root)
        rules, _ = loader.load()

        # Parses rules to a workable format.
        supported = SafeDict(default_value=list)
        for rule in rules:
            full_endpoint = f'{rule.api}.{rule.endpoint}'
            supported[full_endpoint].append(rule)

        __SUPPORTED = ReadOnlyDict(supported)
    return __SUPPORTED
