from typing import Mapping
from pathlib import Path

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.util.dynamic_imports import load_subclasses_from_folder

_FORMATTERS: Mapping[str, BaseFormatter] = {
    ConcreteFormatter.KEY: ConcreteFormatter()
    for ConcreteFormatter in
    load_subclasses_from_folder(
        folder_path=Path(__file__).parent.joinpath('concrete_formatters'),
        base_class=BaseFormatter
    )
}


def get_formatter_from_string(type_: str) -> BaseFormatter:
    if type_ in _FORMATTERS:
        return _FORMATTERS[type_]
    raise DilleNotImplementedError(f"_BaseFormatter.from_string with {type_=}")
