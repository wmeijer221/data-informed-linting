"""
This is a utility script to give the rules in the rulesets 
unique but somewhat consistent IDs.
"""

from pathlib import Path
import json


def create_id_generator():
    counter = 0
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def base36_encode(n):
        encoded = ""
        while n > 0:
            n, rem = divmod(n, 36)
            encoded = chars[rem] + encoded
        return encoded.zfill(4)

    def generator():
        nonlocal counter
        current = counter
        counter += 1
        if current >= 36**4:
            raise ValueError("Maximum ID limit reached (ZZZZ)")
        return base36_encode(current)

    return generator


root = Path("./dille/checkers/api_contracts/ruleset").\
    parent.absolute().joinpath("ruleset")
print(str(root))


def reindex_rules():
    id_gen = create_id_generator()

    # Collects used IDs
    used_ids = set()
    for file in root.iterdir():
        if not (file.is_file() and file.suffix == ".json"):
            continue

        with open(file, 'r', encoding='utf-8') as rule_file:
            rules = json.load(rule_file)
            for rule in rules:
                if "id" in rule:
                    used_ids.add(rule["id"])

    # Generates new IDs
    new_id_count = 0
    for file in root.iterdir():
        if not (file.is_file() and file.suffix == ".json"):
            continue
        new_rules = list()
        with open(file, 'r', encoding='utf-8') as rule_file:
            rules = json.load(rule_file)
            for rule in rules:
                # Skips rules that have an ID
                if "id" not in rule:
                    # Generates an ID that is not already in use.
                    new_id = id_gen()
                    while new_id in used_ids:
                        new_id = id_gen()
                    new_id_count += 1
                else:
                    new_id = rule["id"]

                # Updates ID
                rule["id"] = new_id
                new_rules.append(rule)

        # Writes the new rules.
        with open(file, 'w+', encoding='utf-8') as rule_file:
            json.dump(new_rules, rule_file, indent=4)
            rule_file.write("\n")
            rule_file.flush()

    print(f"Added {new_id_count} rules with new IDs.")


if __name__ == "__main__":
    reindex_rules()
else:
    import logging
    logger = logging.getLogger(__name__)
    logger.warning("You shouldn't import this module. It's a utility script.")
