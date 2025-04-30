from collections.abc import Mapping, Sequence
import logging
from pathlib import Path

from dille.rules.rule import Rule
from dille.util.read_only_dict import ReadOnlyDict
from dille.util.json_directory_reader import DirectoryReader
from dille.definition_loader import DefinitionLoader

RuleMapping = Mapping[str, Sequence[Rule]]

logger = logging.getLogger(__name__)


__DEFAULT_ROOT = Path(__file__).parent.absolute().joinpath("definitions")
__LOADED_RULES: RuleMapping | None = None


class GuaranteeLoader(DefinitionLoader):
    def __init__(self, directory_reader: DirectoryReader):
        super().__init__(directory_reader, Rule)

    def load(self):
        logger.info(f"Loading guarantees from '{str(self._directory_reader)}'")
        rules = super().load()
        rules = ReadOnlyDict(rules)
        return rules
