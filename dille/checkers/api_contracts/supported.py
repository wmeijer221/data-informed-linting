from collections.abc import Mapping, Sequence
import json
import logging
from pathlib import Path

from dille.checkers.api_contracts.rule import Rule
from dille.util.safe_dict import SafeDict
from dille.util.read_only_dict import ReadOnlyDict

logger = logging.getLogger(__name__)

RuleMapping = Mapping[str, Sequence[Rule]]

__SUPPORTED: RuleMapping | None = None


def get_supported_contracts(force_reload: bool = False) -> RuleMapping:
    if __SUPPORTED is None or force_reload:
        logger.info("Reloading contracts")
        __load_supported_contracts()
    return __SUPPORTED


def __load_supported_contracts():
    """Load the supported contracts from the ruleset directory."""
    global __SUPPORTED

    # TODO: make this cofigurable through dille_config
    root = Path(__file__).parent.absolute().joinpath("ruleset")
    logger.info(f"Loading ruleset from '{str(root)}'")

    if not root.exists():
        raise FileNotFoundError(f"Cannot find ruleset directory: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory but found: {root}")

    _id_to_rule_mapping = dict()
    _inheriting_rules = list()
    new_supported = SafeDict(default_value=list)
    for file in root.iterdir():
        if not (file.is_file() and file.suffix == ".json"):
            continue

        logger.info(f"Loading sub-ruleset from '{str(file)}'")

        with open(file, 'r', encoding='utf-8') as rule_file:
            rules = json.load(rule_file)
            if not isinstance(rules, list):
                raise ValueError(f"Expected a list but found: {type(rules)}")

            for rule in rules:
                # TODO: do a thorough check if the rule is structurally and functionally valid.
                if not isinstance(rule, dict):
                    raise ValueError(
                        f"Expected a dictionary but found: {type(rule)}")
                # TODO: consider version etc. as well (i.e., drop the rules that don't fit the current version).
                if "inherits" in rule:
                    _inheriting_rules.append(rule)
                    continue
                if rule["id"] in _id_to_rule_mapping:
                    raise ValueError(f"Duplicate rule ID found: {rule['id']}")
                _id_to_rule_mapping[rule["id"]] = rule
                parsed_rule = Rule.from_dict(rule)
                if not parsed_rule is None:
                    new_supported[parsed_rule.api].append(parsed_rule)

    # Resolves inheriting rules.
    logger.info(f"Loading {len(_inheriting_rules)} inheriting rules")
    for rule in _inheriting_rules:
        if rule.get("inherits") not in _id_to_rule_mapping:
            raise ValueError(
                f"Rule '{rule['id']}' inherits from non-existing rule '{rule['inherits']}'")
        parent_rule = _id_to_rule_mapping[rule["inherits"]]
        my_rule = parent_rule.copy()
        my_rule.update(rule)
        parsed_rule = Rule.from_dict(my_rule)
        new_supported[parsed_rule.api].append(parsed_rule)

    rule_count = sum(len(v) for v in new_supported.values())
    logger.info(f"Loaded {rule_count} rules from {len(new_supported)} APIs")

    __SUPPORTED = ReadOnlyDict(new_supported)
