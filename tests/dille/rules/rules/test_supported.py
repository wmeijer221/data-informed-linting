"""Class which test ChainIndexingPandasChecker."""

from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule

from dille.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.util.json_directory_reader import JsonDirectoryReader


class TestSupported:
    """Class which test ChainIndexingPandasChecker."""

    def test_loads_ruleset(self):
        """Test if the ruleset is loaded correctly."""

        # This will load the ruleset and check if it is valid.

        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(default_config.rule_definition_path)
        rule_reader = RuleLoader(reader)
        contracts = rule_reader.load_per_api_endpoint()
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Rule) for v in contracts.values() for r in v)
