from collections.abc import Mapping
import logging

from dille.guarantees.guarantee import Guarantee
from dille.util.read_only_dict import ReadOnlyDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definitions.definition_loader_per_api_endpoint import DefinitionLoaderPerAPIEndpoint

logger = logging.getLogger(__name__)


class GuaranteeLoader(DefinitionLoaderPerAPIEndpoint):
    def __init__(self, directory_reader: DirectoryReader):
        super().__init__(directory_reader, definition_type=Guarantee)

    def load_per_api_endpoint(self) -> ReadOnlyDict[str, Guarantee]:
        logger.info(f"Loading guarantees from '{str(self._directory_reader)}'")
        guarantees: Mapping[str, Guarantee] = super().load_per_api_endpoint()
        guarantees = ReadOnlyDict(guarantees)
        logger.info(f"Loaded guarantees from {len(guarantees)} endpoints")
        return guarantees
