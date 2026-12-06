"""
A rule selection for checker tests that walk a script only for the state that the checker builds, such as the tests of
tracers and resolvers. With `TARGET_RULES = NO_RULES`, the checker traces the script without evaluating any rule.
"""

# A rule ID prefix that no rule has, which `test_no_rules.py` checks. The selection can't be empty instead: an empty
# selection selects every rule, as `TARGET_RULES` and the checker's `rule_include_prefixes` treat it as no filter.
_NO_RULES_PREFIX = "NO-RULES"

NO_RULES: list[str] = [_NO_RULES_PREFIX]
