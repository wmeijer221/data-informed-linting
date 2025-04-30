"""Class which test ChainIndexingPandasChecker."""

from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule

from dille.util.json_directory_reader import JsonDirectoryReader
from dille.config import get_setting, ConfigKeys


class TestSupported:
    """Class which test ChainIndexingPandasChecker."""

    def test_loads_ruleset(self):
        """Test if the ruleset is loaded correctly."""

        # This will load the ruleset and check if it is valid.

        contracts = RuleLoader(JsonDirectoryReader(get_setting(ConfigKeys.RuleDefinitionPath))).load_per_api_endpoint()
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Rule) for v in contracts.values() for r in v)
