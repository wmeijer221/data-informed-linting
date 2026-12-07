from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Tuple

if TYPE_CHECKING:
    from pandas import DataFrame

from dille.astroid_tools.node_to_string import node_to_string
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import PropertyCalculator, ShadowProperty, get_shadow_property
from dille.util.check_type import check_type


class BasePandasReadCSVPropertyCalculator(ABC):
    """
    Base class for calculating properties on the root dataset
    loaded using `pandas.read_csv`. Caches the calculated properties
    and returns those for future requests.
    """

    KEY = ""

    def __init__(self, config: DatasetApiConflictCheckerConfig) -> None:
        if self.KEY == "":
            raise ValueError("Inheriting classes must overwrite `self.KEY`.")
        self._config = config
        self._data_frame = None
        self._cache = dict()
        self._csv_filename = ""

    def get_cache(self) -> dict[Tuple[str | None, ...], Any]:
        return self._cache

    def get_csv_file_name(self) -> str:
        return self._csv_filename

    def load_dataframe(self, context: GuaranteeCalculationContext) -> "DataFrame":
        # TODO: All loaders exclusively use the kwargs, so passing the entire context is too broad (#100).
        if self._data_frame is None:
            self._data_frame = self._pandas_read_csv(context)
            if len(self._csv_filename) <= 0:
                raise ValueError("Inheriting classes must set `self._csv_filename`")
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
        shadow_prop = get_shadow_property(calculator)
        shadow_prop = check_type(shadow_prop, ShadowProperty)
        key = (
            node_to_string(context.node),
            context.property_name,
            context.output_idx,
            context.target_column,
            shadow_prop.name,
        )
        return key

    @abstractmethod
    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> "DataFrame":
        """
        Reads the dataset of the reading call as a single DataFrame that respects every argument of the call (e.g.,
        `sep`, `index_col`, or `usecols`), as the shadow property calculators assume.
        """
        # NOTE: The complete and sampled loaders respect the options in `csv_loaders/parsing_options.py`. As a best effort,
        # they ignore other arguments of the call (e.g., `chunksize` or `nrows`) with a warning, so the loaded dataset
        # may then differ from the one that the call reads.

    def _calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        if self._data_frame is None:
            raise RuntimeError("`load_dataframe` must be called before `calculate`")
        prop = calculator(context, self._data_frame)
        return prop
