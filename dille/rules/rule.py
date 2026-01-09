from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Any
from copy import deepcopy

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)


@dataclass(frozen=True, kw_only=True)
class BasicRule(Definition, ConstructorParameterPrerequisite, CallParameterPrerequisite):
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    variables: Optional[Mapping[str, Any]] = None
    source: Optional[str] = None

    def __str__(self):
        return f"{self.rule_name} ({self.id}): {self.evaluator_function}"


@dataclass(frozen=True, kw_only=True)
class CompoundRule(BasicRule):
    sub_rules: list[BasicRule]


Rule = BasicRule | CompoundRule
_SUB_DEF_KEY = 'sub_rules'


def rule_factory(kwargs: dict) -> Rule:
    """Factory for regular and compound rules."""
    if _SUB_DEF_KEY not in kwargs:
        new_definition = BasicRule(**kwargs)
        return new_definition
    # It's a compound definition
    sub_definitions = kwargs[_SUB_DEF_KEY]
    del kwargs[_SUB_DEF_KEY]
    sub_defs = list()
    for i, definition in enumerate(sub_definitions, start=1):
        sub_definition_kwargs = deepcopy(kwargs)
        sub_definition_kwargs.update(definition)
        sub_definition_kwargs['id'] = sub_definition_kwargs["id"] + \
            "-sub-" + str(i)
        sub_def = rule_factory(sub_definition_kwargs)
        sub_defs.append(sub_def)
    new_definition = CompoundRule(**kwargs, sub_rules=sub_defs)
    return new_definition
