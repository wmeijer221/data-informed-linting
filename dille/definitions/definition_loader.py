from collections.abc import Mapping, Sequence
from copy import deepcopy
import itertools
import logging
from typing import TypeVar, Callable, Optional, Type, Generic


from dille.definitions.definition import Definition
from dille.util.json_directory_reader import DirectoryReader
from dille.util.dicts.safe_dict import SafeDict
from dille.definitions.definition_id_builder import DefintionIDBuilder


TDefinition = TypeVar("TDefinition", bound=Definition)

DEFAULT_TEMPLATE_KEY = "template_definitions"
DEFAULT_API_KEY = "api_definitions"
DEFAULT_ENDPOINT_KEY = "endpoint_definitions"
DEFAULT_CONCRETE_KEY = "concrete_definitions"
DEFAULT_INHERITS_KEY = "inherits"
DEFAULT_ID_KEY = "id"

DEFAULT_VARIABLES_KEY = "variables"


logger = logging.getLogger(__name__)


class DefinitionLoaderException(Exception):
    _PREFIX = "Could not load definitions from"

    def __init__(self, path: str, inner_ex: Optional[Exception] = None, *args):
        if inner_ex:
            super().__init__(DefinitionLoaderException._PREFIX, path, inner_ex, *args)
        else:
            super().__init__(DefinitionLoaderException._PREFIX, path, *args)


# TODO: Rethink the whole rule loading system. Currently, it's quite horrible to implement
# new rules and add new logic/constraints to the definition loader. The whole thing is
# unnecessarily complex. I'm quite a big fan of using indirect loading of python files for this.
class DefinitionLoader(Generic[TDefinition]):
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
        definition_factory: Callable[[Mapping], TDefinition],
        definition_type: Type[TDefinition],
        load_depricated: bool,
        template_key: str = DEFAULT_TEMPLATE_KEY,
        api_key: str = DEFAULT_API_KEY,
        endpoint_key: str = DEFAULT_ENDPOINT_KEY,
        concrete_key: str = DEFAULT_CONCRETE_KEY,
        inherits_key: str = DEFAULT_INHERITS_KEY,
        id_key: str = DEFAULT_ID_KEY,
    ):
        self._definition_factory = definition_factory
        self._definition_type = definition_type
        self._directory_reader = directory_reader

        self._load_depricated = load_depricated

        self._template_key = template_key
        self._api_key = api_key
        self._endpoint_key = endpoint_key
        self._concrete_key = concrete_key
        self._inherits_key = inherits_key
        self._id_key = id_key

        self._id_to_definition_mapping = dict()
        self._inheriting_definitions = list()
        self._definitions = SafeDict[str, list](default_value=list)

        self._id_builders = dict()

    def load(self) -> Sequence[TDefinition]:
        try:
            return self._load()
        except Exception as ex:
            raise DefinitionLoaderException(self._directory_reader._root, ex)

    def _load(self) -> Sequence[TDefinition]:
        loaded_definitions: Sequence[TDefinition] = list()
        for def_path, raw_definitions in self._directory_reader.load():
            try:
                for raw_def in raw_definitions:
                    new_defs = self._parse_definitions(raw_def)
                    loaded_definitions.extend(new_defs)
            except Exception as ex:
                raise DefinitionLoaderException(def_path, ex)
        logger.info(f"{type(self)} loaded {len(loaded_definitions)} entries.")
        if self._load_depricated and len(depr := [definition for definition in loaded_definitions if definition.is_depricated]) > 0:
            logger.warning(
                f"Deprication warning: {len(depr)} out of {len(loaded_definitions)} definitions are depricated.")
        return loaded_definitions

    def _parse_definitions(self, raw_definitions: Mapping[Mapping]) -> Sequence[TDefinition]:
        if self._template_key in raw_definitions:
            template_definitions: Sequence[Mapping] = raw_definitions[self._template_key]
            template_definitions = self._load_template_definitions(
                template_definitions)
        else:
            template_definitions = dict()

        api_definitions: Sequence[Mapping] = raw_definitions[self._api_key]
        endpoint_definitions = self._load_endpoint_definitions_from_api(
            api_definitions, template_definitions)
        return endpoint_definitions

    def _load_template_definitions(self, template_definitions: Sequence[Mapping]) -> Mapping[str, Mapping]:
        loaded_template_definitions = dict()
        for template in template_definitions:
            base = {key: value for key, value in template.items() if key !=
                    self._concrete_key}
            for definition in template[self._concrete_key]:
                full_def = deepcopy(base)
                full_def.update(definition)
                if DEFAULT_VARIABLES_KEY in full_def and DEFAULT_VARIABLES_KEY in base:
                    full_def[DEFAULT_VARIABLES_KEY].update(
                        base[DEFAULT_VARIABLES_KEY])
                loaded_template_definitions[definition[self._id_key]
                                            ] = definition
        return loaded_template_definitions

    def _load_endpoint_definitions_from_api(  # noqa: C901
        self, raw_api_definitions: Sequence[Mapping], template_definitions: Mapping[str, Mapping]
    ) -> Sequence[TDefinition]:
        id_class = str(self._definition_type.__qualname__).upper()[0]
        if id_class not in self._id_builders:
            self._id_builders[id_class] = DefintionIDBuilder(id_class=id_class)
        id_builder = self._id_builders[id_class]
        loaded_definitions: Sequence[TDefinition] = list()
        for api in raw_api_definitions:
            api_params = {key: value for key,
                          value in api.items() if key != self._endpoint_key}

            for endpoint_definitions in api[self._endpoint_key]:
                endpoint_params = {
                    key: value for key, value in endpoint_definitions.items() if key != self._concrete_key
                }

                for concrete_definition in endpoint_definitions[self._concrete_key]:
                    complete_definition = dict()

                    variables = dict()
                    if self._inherits_key in concrete_definition:
                        parent_definition = concrete_definition[self._inherits_key]
                        template = template_definitions[parent_definition]
                        complete_definition.update(template)
                        if DEFAULT_VARIABLES_KEY in template:
                            variables.update(template[DEFAULT_VARIABLES_KEY])
                        del complete_definition[self._id_key]

                    complete_definition.update(api_params)
                    complete_definition.update(endpoint_params)
                    complete_definition.update(concrete_definition)

                    if DEFAULT_VARIABLES_KEY in api_params:
                        variables.update(api_params[DEFAULT_VARIABLES_KEY])
                    if DEFAULT_VARIABLES_KEY in endpoint_params:
                        variables.update(
                            endpoint_params[DEFAULT_VARIABLES_KEY])
                    if DEFAULT_VARIABLES_KEY in concrete_definition:
                        variables.update(
                            concrete_definition[DEFAULT_VARIABLES_KEY])
                    if len(variables) > 0:
                        complete_definition[DEFAULT_VARIABLES_KEY] = variables

                    if self._inherits_key in complete_definition:
                        del complete_definition[self._inherits_key]

                    dropped_keys = [
                        key for key in complete_definition.keys() if key.startswith("_")]
                    for key in dropped_keys:
                        del complete_definition[key]

                    apis = complete_definition["api"]
                    has_one_api = isinstance(apis, str)
                    if has_one_api:
                        apis = [apis]

                    endpoints = complete_definition["endpoint"]
                    has_one_endpoint = isinstance(endpoints, str)
                    if has_one_endpoint:
                        endpoints = [endpoints]

                    has_multiple_definitions = not (
                        has_one_api and has_one_endpoint)

                    raw_api_definition = f"{apis[0]}.{endpoints[0]}"
                    id = id_builder.build_definition_id(raw_api_definition)

                    for idx, (api, endpoint) in enumerate(itertools.product(apis, endpoints)):
                        complete_definition["api"] = api
                        complete_definition["endpoint"] = endpoint
                        used_id = id
                        if has_multiple_definitions:
                            suffix = chr(ord("a") + idx)
                            used_id = f"{used_id}{suffix}"
                        complete_definition["id"] = used_id

                        ignored_keys = [
                            key for key in complete_definition.keys() if key.startswith("_")]
                        for key in ignored_keys:
                            del complete_definition[key]

                        new_definition = self._definition_factory(
                            complete_definition)
                        if self._load_depricated or not new_definition.is_depricated:
                            loaded_definitions.append(new_definition)

        return loaded_definitions
