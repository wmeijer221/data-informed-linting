from collections.abc import Mapping, Sequence
import json
import logging
from pathlib import Path

from dille.checkers.api_contracts.rule import Rule
from dille.util.safe_dict import SafeDict
from dille.util.read_only_dict import ReadOnlyDict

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

    def load(self) -> ReadOnlyDict:
        if not self.__root.exists():
            raise FileNotFoundError(
                f"Cannot find ruleset directory: {self.__root}")
        if not self.__root.is_dir():
            raise NotADirectoryError(
                f"Expected a directory but found: {self.__root}")

        logger.info(f"Loading ruleset from '{str(self.__root)}'")

        self.__load_rules()
        self.__resolve_inheriting_rules()

        rule_count = sum(len(v) for v in self._supported.values())
        logger.info(
            f"Loaded {rule_count} rules from {len(self._supported)} APIs")

        return ReadOnlyDict(self._supported)

    def __load_rules(self):
        # TODO: Clean this up a little.
        for file in self.__root.iterdir():
            if not (file.is_file() and file.suffix == ".json"):
                continue

            logger.info(f"Loading sub-ruleset from '{str(file)}'")

            with open(file, 'r', encoding='utf-8') as rule_file:
                rules = json.load(rule_file)
                if not isinstance(rules, list):
                    raise ValueError(
                        f"Expected a list but found: {type(rules)}")

                for rule in rules:
                    # TODO: do a thorough check if the rule is structurally and functionally valid.
                    if not isinstance(rule, dict):
                        raise ValueError(
                            f"Expected a dictionary but found: {type(rule)}")
                    # TODO: consider version etc. as well (i.e., drop the rules that don't fit the current version).
                    if "inherits" in rule:
                        self._inheriting_rules.append(rule)
                        continue
                    if rule["id"] in self._id_to_rule_mapping:
                        raise ValueError(
                            f"Duplicate rule ID found: {rule['id']}")
                    self._id_to_rule_mapping[rule["id"]] = rule
                    parsed_rule = Rule.from_dict(rule)
                    if not parsed_rule is None:
                        self._supported[parsed_rule.api].append(parsed_rule)

    def __resolve_inheriting_rules(self):
        logger.info(f"Loading {len(self._inheriting_rules)} inheriting rules")
        for rule in self._inheriting_rules:
            if rule.get("inherits") not in self._id_to_rule_mapping:
                raise ValueError(
                    f"Rule '{rule['id']}' inherits from non-existing rule '{rule['inherits']}'")
            parent_rule = self._id_to_rule_mapping[rule["inherits"]]
            my_rule = parent_rule.copy()
            my_rule.update(rule)
            parsed_rule = Rule.from_dict(my_rule)
            self._supported[parsed_rule.api].append(parsed_rule)


def get_supported_contracts(force_reload: bool = False, root: Path = __DEFAULT_ROOT) -> RuleMapping:
    global __SUPPORTED
    if __SUPPORTED is None or force_reload:
        logger.info("Reloading contracts")
        loader = RuleLoader(root)
        __SUPPORTED = loader.load()
    return __SUPPORTED
