import regex as re


def get_pattern_for_definition(rule_name: str) -> re.Pattern:
    rule_name = rule_name.lower().replace(" ", "-")
    pat = r"dille-dil[a-z]{1}[a-z]{7}[0-9]{4}[a-z]?-" + rule_name
    # pat = re.compile(pat)
    return pat
