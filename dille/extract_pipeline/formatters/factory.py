from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.formatters.puml_formatter import PUMLFormatter
from dille.exceptions.dille_not_implemented import DilleNotImplementedError


def get_formatter_from_string(type_: str) -> BaseFormatter:
    match(type_):
        case 'puml':
            return PUMLFormatter()
        case _:
            raise DilleNotImplementedError(f"_BaseFormatter.from_string with {type_=}")
