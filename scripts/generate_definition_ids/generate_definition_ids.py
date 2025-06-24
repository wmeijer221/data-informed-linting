from dille.guarantees.loading import GuaranteeLoader
import regex as re
from dille.util.safe_dict import SafeDict
from dille.rules.rule import Rule
from dille.rules.loading import RuleLoader
from typing import Sequence

from dille.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.util.json_directory_reader import JsonDirectoryReader


def has_capital(word: str) -> bool:
    return any(c.isupper() for c in word)


def to_acr(word: str) -> str:
    word = word.upper()
    return word


def generate_id(api: str) -> str:
    parts = api.split(".")

    module = to_acr(parts[0])
    endpoint = to_acr(parts[-1])
    if len(parts) > 2:
        cls = parts[-2]
        if has_capital(cls):
            cls = to_acr(cls)
            endpoint = "".join((cls[0], endpoint[:2]))
    padding = "XXXXX"
    key = "".join((module[:2], endpoint[:3]))
    key = "".join((key, padding[len(key):]))
    print(key)
    return key


def has_capital(word: str) -> bool:
    return any(c.isupper() for c in word)


def to_acr(word: str) -> str:
    word = word.replace("_", "").upper()
    return word


def generate_id(api: str) -> str:
    parts = api.split(".")

    module = to_acr(parts[0])
    endpoint = to_acr(parts[-1])
    if len(parts) > 2:
        cls = parts[-2]
        if has_capital(cls):
            cls = to_acr(cls)
            endpoint = "".join((cls[0:2], endpoint[:2]))
    print(endpoint)
    padding = "XXXXXXX"
    key = "".join((module[:3], endpoint[:4]))
    key = "".join((key, padding[len(key):]))
    key = f"DIL{key}"
    return key


def does_not_end_with_number(s):
    return not s[-1].isdigit() if s else True


def generate_with(reader: JsonDirectoryReader, rule_reader: RuleLoader):
    rules: Sequence[Rule] = rule_reader.load()
    old_to_new_mapping = SafeDict(default_value=list)
    for idx, rule in enumerate(rules):
        api = f'{rule.api}.{rule.endpoint}'
        id = generate_id(api)
        old_id = rule.id
        type = old_id[4]
        no = str(idx).zfill(4)
        new_id = f'{id}{type}{no}'

        if does_not_end_with_number(old_id):
            old_id = old_id[:-1]
        # print(id, api, new_id)

        old_to_new_mapping[old_id].append(new_id)

    print(old_to_new_mapping)

    for file in reader._iterate_through_files(reader._root):
        with open(file, 'r') as input_file:
            data: str = input_file.read()

            for old_id, new_ids in old_to_new_mapping.items():
                for new_id in new_ids:
                    data = re.sub(old_id, new_id, data, count=1)

            print(file)
            print(data)
            print()
            print()
            print()


# default_config = DatasetApiConflictCheckerConfig()
# reader = JsonDirectoryReader(default_config.rule_definition_path)
# rule_reader = RuleLoader(reader)
# generate_with(reader, rule_reader)

# reader = JsonDirectoryReader(default_config.guarantee_definition_path)
# guarantee_reader = GuaranteeLoader(reader)
# generate_with(reader, guarantee_reader)
print(generate_id('sklearn.preprocessing.LabelEncoder.fit'))
