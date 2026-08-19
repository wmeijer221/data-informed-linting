from typing import Any, Tuple

from pandas import DataFrame

from dille.astroid.node_to_string import node_to_string
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import PROP_CALCULATOR_NAME, PropertyCalculator


class BasePandasReadCSVPropertyCalculator:
    """
    Base class for calculating properties on the root dataset
    loaded using `pandas.read_csv`. Caches the calculated properties
    and returns those for future requests.
    """

    KEY = ""

    def __init__(self, config: DatasetApiConflictCheckerConfig) -> None:
        assert self.KEY != "", "Inheriting classes must overwrite `self.KEY`."
        self._config = config
        self._data_frame = None
        self._cache = dict()
        self._csv_filename = ""

    def get_cache(self) -> dict[Tuple[str | None, ...], Any]:
        return self._cache

    def get_csv_file_name(self) -> str:
        return self._csv_filename

    def load_dataframe(self, context: GuaranteeCalculationContext) -> DataFrame:
        # TODO: We must rethink whether passing the entire context is necessary.
        # All loaders exclusively use the kwargs, so the interface is too broad.
        if self._data_frame is None:
            self._data_frame = self._pandas_read_csv(context)
            assert len(self._csv_filename) > 0, "Inheriting classes must set `self._csv_filename`"
        return self._data_frame

    def calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        key = self._build_cache_key(calculator, context)
        if key in self._cache:
            prop = self._cache[key]
            return prop

        prop = self._calculate(calculator, context)
        self._cache[key] = prop
        return prop

    def _build_cache_key(
        self, calculator: PropertyCalculator, context: GuaranteeCalculationContext
    ) -> Tuple[str | Any | None, ...]:
        key = (
            node_to_string(context.node),
            context.property_name,
            context.output_idx,
            context.target_column,
            getattr(calculator, PROP_CALCULATOR_NAME, None),
        )
        return key

    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> DataFrame:
        raise DilleNotImplementedError("`BasePandasLoader` need to implement `pandas_read_csv`")

    def _calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        assert self._data_frame is not None, "`load_dataframe` must be called before `calculate`"
        prop = calculator(context, self._data_frame)
        return prop
