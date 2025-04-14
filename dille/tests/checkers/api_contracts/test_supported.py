"""Class which test ChainIndexingPandasChecker."""

import dille
import dille.checkers
import dille.checkers.api_contracts
import dille.checkers.api_contracts.supported
from dille.checkers.api_contracts.rule import Rule

import logging
logger = logging.getLogger(__name__)


class TestSupported():
    """Class which test ChainIndexingPandasChecker."""

    def test_loads_ruleset(self):
        """Test if the ruleset is loaded correctly."""

        # This will load the ruleset and check if it is valid.

        contracts = dille.checkers.api_contracts.supported.get_supported_contracts(
            force_reload=True)
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Rule) for v in contracts.values() for r in v)
