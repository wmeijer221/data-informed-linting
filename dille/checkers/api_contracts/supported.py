from dille.checkers.api_contracts.sklearn_rf import (
    sklearn_rf_constructor,
    sklearn_rf_fit
)
from dille.checkers.api_contracts.sklearn_svc import sklearn_svm_SVC_fit
from collections.abc import Mapping
import json
import logging
from pathlib import Path

from dille.checkers.api_contracts.types import Contract
from dille.checkers.api_contracts.rule import Rule
from dille.util.safe_dict import SafeDict
from dille.util.read_only_dict import ReadOnlyDict

logger = logging.getLogger(__name__)


__SUPPORTED: Mapping[str, Contract] | None = None


def get_supported_contracts(force_reload: bool = False) -> Mapping[str, Contract]:
    if __SUPPORTED is None or force_reload:
        logger.info("Reloading contracts")
        __load_supported_contracts()
    return __SUPPORTED


def __load_supported_contracts():
    """Load the supported contracts from the ruleset directory."""
    global __SUPPORTED

    root = Path(__file__).parent.absolute().joinpath("ruleset")
    logger.info(f"Loading ruleset from '{str(root)}'")

    if not root.exists():
        raise FileNotFoundError(f"Cannot find ruleset directory: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory but found: {root}")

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
                parsed_rule = Rule.from_dict(rule)
                # TODO: Remove this in the future as evaluator rules should never be None
                if not parsed_rule.evaluator_function_instance is None:
                    new_supported[parsed_rule.api].append(parsed_rule)

    rule_count = sum(len(v) for v in new_supported.values())
    logger.info(f"Loaded {rule_count} rules from {len(new_supported)} APIs")

    __SUPPORTED = ReadOnlyDict(new_supported)


__SUPPORTED: Mapping[str, Contract] = {
    "sklearn.svm.SVC.fit": sklearn_svm_SVC_fit,
    "sklearn.ensemble.RandomForestClassifier": sklearn_rf_constructor,
    "sklearn.ensemble.RandomForestClassifier.fit": sklearn_rf_fit
}
