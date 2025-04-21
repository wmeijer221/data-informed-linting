from dataclasses import dataclass
from typing import Optional, Dict, Any, Sequence, Tuple


@dataclass
class ParameterPrerequisite:
    required: Any
    default: Any


@dataclass
class Rule:
    id: str
    api: str
    endpoint: str
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    parameters: Optional[Sequence[str]] = None
    threshold: Optional[Any] = None
    variables: Optional[Dict[str, Any]] = None
    with_constructor_parameter: Optional[Dict[str,
                                              ParameterPrerequisite]] = None

    def __init__(
        self,
        id: str,
        api: str,
        endpoint: str,
        version: str,
        importance: str,
        rule_name: str,
        evaluator_function: str,
        description: str,
        parameters: Optional[Sequence[str]] = None,
        threshold: Optional[Any] = None,
        variables: Optional[Dict[str, Any]] = None,
        with_constructor_parameter: Optional[Dict[str, Dict[str, Any]]] = None
    ):
        self.id = id
        self.api = api
        self.endpoint = endpoint
        self.version = version
        self.importance = importance
        self.rule_name = rule_name
        self.evaluator_function = evaluator_function
        self.description = description
        self.parameters = parameters
        self.threshold = threshold
        self.variables = variables
        if with_constructor_parameter is not None:
            self.with_constructor_parameter = {
                key: ParameterPrerequisite(**value)
                for key, value in with_constructor_parameter.items()
            }
