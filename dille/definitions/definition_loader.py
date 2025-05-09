from collections.abc import Mapping, Sequence
from copy import deepcopy
import logging
from typing import TypeVar, Type, Any


from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    ParameterPrerequisite,
)
from dille.util.json_directory_reader import DirectoryReader
from dille.util.safe_dict import SafeDict


TDefinition = TypeVar("TDefinition", bound=Definition)

DEFAULT_TEMPLATE_KEY = "template_definitions"
DEFAULT_API_KEY = "api_definitions"
DEFAULT_ENDPOINT_KEY = "endpoint_definitions"
DEFAULT_CONCRETE_KEY = "concrete_definitions"
DEFAULT_INHERITS_KEY = "inherits"
DEFAULT_ID_KEY = "id"

DEFAULT_VARIABLES_KEY = "variables"


logger = logging.getLogger(__name__)


class DefinitionLoader:
    """
    A definition specifies some property of an API.
    In this context, we have concrete and template definitions, such that concrete definitions can inherit templates.

    We can define three things:
        - higher-level templates,
        - Properties that are shared at an API level, and
        - Properties that are specific to some API end point.

    The general structure of a definition file is as follows
    (where arrays can be arbitrarily long):

    ```
    {
        "template_definitions": [
            {
                "some_shared_template_property": "some value",
                "concrete_definitions": [
                    {
                        "id": "ASDFG125",
                        "some_property": "some value"
                    }
                ]
            }
        ],
        "api_definitions": [
            {
                "api": "my.api.endpoint",
                "endpoint_definitions": [
                    {
                        "endpoint": "fit",
                        "some_shared_concrete_property": "some value",
                        "concrete_definitions": [
                            {
                                "id": "ASDFG123",
                                "inherits": "ASDFG125"
                            },
                            {
                                "id": "ASDFG124",
                                "some_property": "some value"
                            }
                        ]
                    }
                ]
            }
        ]
    }
    ```
    """

    def __init__(
        self,
        directory_reader: DirectoryReader,
        definition_type: Type[TDefinition],
        template_key: str = DEFAULT_TEMPLATE_KEY,
        api_key: str = DEFAULT_API_KEY,
        endpoint_key: str = DEFAULT_ENDPOINT_KEY,
        concrete_key: str = DEFAULT_CONCRETE_KEY,
        inherits_key: str = DEFAULT_INHERITS_KEY,
        id_key: str = DEFAULT_ID_KEY,
    ):
        assert issubclass(definition_type, Definition)

        self._definition_type = definition_type
        self._directory_reader = directory_reader

        self._template_key = template_key
        self._api_key = api_key
        self._endpoint_key = endpoint_key
        self._concrete_key = concrete_key
        self._inherits_key = inherits_key
        self._id_key = id_key

        self._id_to_definition_mapping = dict()
        self._inheriting_definitions = list()
        self._definitions = SafeDict(default_value=list)

    def load(self) -> Mapping[str, TDefinition]:
        loaded_definitions = list()
        for _, raw_definitions in self._directory_reader.load():
            for raw_def in raw_definitions:
                new_defs = self._parse_definitions(raw_def)
                loaded_definitions.extend(new_defs)
        return loaded_definitions

    def _parse_definitions(self, raw_definitions: Mapping[Mapping]) -> Sequence[TDefinition]:
        if self._template_key in raw_definitions:
            template_definitions: Sequence[Mapping] = raw_definitions[self._template_key]
            template_definitions = self._load_template_definitions(template_definitions)
        else:
            template_definitions = dict()

        api_definitions: Sequence[Mapping] = raw_definitions[self._api_key]
        endpoint_definitions = self._load_endpoint_definitions_from_api(api_definitions, template_definitions)
        return endpoint_definitions

    def _load_template_definitions(self, template_definitions: Sequence[Mapping]) -> Mapping[str, Mapping]:
        loaded_template_definitions = dict()
        for template in template_definitions:
            base = {key: value for key, value in template.items() if key != self._concrete_key}
            for definition in template[self._concrete_key]:
                definition = dict(deepcopy(definition))
                definition.update(base)
                loaded_template_definitions[definition[self._id_key]] = definition
        return loaded_template_definitions

    def _load_endpoint_definitions_from_api(
        self, raw_api_definitions: Sequence[Mapping], template_definitions: Mapping[str, Mapping]
    ) -> Sequence[TDefinition]:
        loaded_definitions = list()
        for api in raw_api_definitions:
            api_params = {key: value for key, value in api.items() if key != self._endpoint_key}

            for endpoint_definitions in api[self._endpoint_key]:
                endpoint_params = {
                    key: value for key, value in endpoint_definitions.items() if key != self._concrete_key
                }

                for concrete_definition in endpoint_definitions[self._concrete_key]:
                    complete_definition = dict()

                    if self._inherits_key in concrete_definition:
                        parent_definition = concrete_definition[self._inherits_key]
                        template = template_definitions[parent_definition]
                        complete_definition.update(template)
                        del complete_definition[self._id_key]

                    complete_definition.update(api_params)
                    complete_definition.update(endpoint_params)
                    complete_definition.update(concrete_definition)

                    variables = dict()
                    if DEFAULT_VARIABLES_KEY in api_params:
                        variables.update(api_params[DEFAULT_VARIABLES_KEY])
                    if DEFAULT_VARIABLES_KEY in endpoint_params:
                        variables.update(endpoint_params[DEFAULT_VARIABLES_KEY])
                    if DEFAULT_VARIABLES_KEY in concrete_definition:
                        variables.update(concrete_definition[DEFAULT_VARIABLES_KEY])
                    if len(variables) > 0:
                        complete_definition[DEFAULT_VARIABLES_KEY] = variables

                    if self._inherits_key in complete_definition:
                        del complete_definition[self._inherits_key]

                    self._parse_prerequisites_to_objects(complete_definition)

                    new_definition = self._definition_type(**complete_definition)
                    loaded_definitions.append(new_definition)

        return loaded_definitions

    def _parse_prerequisites_to_objects(self, complete_definition: Mapping[str, Any]):
        # TODO: This is too tightly coupled with `ConstructorParameterPrerequisite`
        con_key = "with_constructor_parameter"
        if (
            not issubclass(self._definition_type, ConstructorParameterPrerequisite)
            or con_key not in complete_definition
        ):
            return
        param = complete_definition[con_key]
        new_constructor_parameters = dict()
        for keyword, prerequisite in param.items():
            real_prereq = ParameterPrerequisite(keyword=keyword, **prerequisite)
            new_constructor_parameters[keyword] = real_prereq
        complete_definition[con_key] = new_constructor_parameters
