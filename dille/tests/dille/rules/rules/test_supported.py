"""Class which test ChainIndexingPandasChecker."""

from dille.rules.loading import load_rules
from dille.rules.rule import Rule


class TestSupported:
    """Class which test ChainIndexingPandasChecker."""

    def test_loads_ruleset(self):
        """Test if the ruleset is loaded correctly."""

        # This will load the ruleset and check if it is valid.

        contracts = load_rules(force_reload=True)
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Rule) for v in contracts.values() for r in v)
