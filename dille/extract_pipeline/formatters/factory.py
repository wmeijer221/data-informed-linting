from pathlib import Path
from typing import Mapping, Type

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.util.importing.dynamic_imports import load_subclasses_from_folder

_FORMATTERS: Mapping[str, Type[BaseFormatter]] = {
    ConcreteFormatter.KEY: ConcreteFormatter
    for ConcreteFormatter in load_subclasses_from_folder(
        folder_path=Path(__file__).parent.joinpath("concrete_formatters"), base_class=BaseFormatter
    )
}


def get_formatter_from_string(type_: str, **kwargs) -> BaseFormatter:
    if type_ in _FORMATTERS:
        FormatterType = _FORMATTERS[type_]
        formatter = FormatterType(**kwargs)
        return formatter
    raise DilleNotImplementedError(f"_BaseFormatter.from_string with {type_=}")


def get_supported_formatting_types() -> list[str]:
    supported = list(_FORMATTERS.keys())
    supported.sort(reverse=True)
    return supported
