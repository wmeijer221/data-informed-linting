from collections.abc import Mapping

from dille.guarantees.guarantee import Guarantee
from dille.util.dicts.read_only_dict import ReadOnlyDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definitions.definition_loader_per_api_endpoint import DefinitionLoaderPerAPIEndpoint


class GuaranteeLoader(DefinitionLoaderPerAPIEndpoint):
    def __init__(self, directory_reader: DirectoryReader, load_depricated: bool = True):
        super().__init__(
            directory_reader,
            definition_factory=lambda kwargs: Guarantee(**kwargs),
            definition_type=Guarantee,
            load_depricated=load_depricated,
        )

    def load_per_api_endpoint(self) -> ReadOnlyDict[str, Guarantee]:
        guarantees: Mapping[str, Guarantee] = super().load_per_api_endpoint()
        guarantees = ReadOnlyDict(guarantees)
        return guarantees
