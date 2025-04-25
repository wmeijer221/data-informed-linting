from collections.abc import Mapping, Callable, Sequence
import logging
# TODO: Use TypeVar instead of Any?
from typing import Any, Tuple

from dille.rules.properties.property import DataProperty

logger = logging.getLogger(__name__)


class PropertyContainer:
    """Contains all properties of a single dataset."""

    def __init__(self):
        self._properties: Mapping[str, DataProperty] = dict()

    def __getitem__(self, key: str) -> DataProperty | None:
        if key not in self._properties:
            return None
        return self._properties[key]

    def __setitem__(self, key: str, value: DataProperty):
        if key in self._properties:
            logger.info(f"Overwriting property {key}")
        self._properties[key] = value

    def get(self, key: str) -> Any | None:
        return self[key]

    def set(self, key: str, value: DataProperty):
        self[key] = value

    def delete(self, key: str):
        if key in self._properties:
            del self._properties[key]

    def keys(self) -> Sequence[str]:
        keys = list(self._properties.keys())
        return keys

    def _to_key(self, callable: Callable) -> str:
        key = f'{callable.__module__}.{callable.__qualname__}'
        return key

    def _to_complex_key(self, callables: Sequence[Callable]) -> str:
        components = [self._to_key(callable) for callable in callables]
        complex_key = ";".join(components)
        return complex_key

    def _calculate_from_callable(
        _self, key: str,
        calculate: Callable[[], Any],
        *args,
        **kwargs
    ) -> DataProperty:
        val = calculate(*args, **kwargs)
        prop = DataProperty(name=key, value=val, granularity="")
        _self[key] = prop
        return prop

    def _get_or_calculate_from_callable(
        _self, key: str | None,
        calculate: Callable[[], Any],
        **kwargs
    ) -> DataProperty:
        """Calculates the data property by invoking the method."""
        if key is None:
            key = _self._to_key(calculate)

        if key in _self._properties:
            return _self._properties[key], key

        prop = _self._calculate_from_callable(key, calculate, **kwargs)
        return prop

    def get_or_calculate(
        _self, *, key: str | None = None,
        calculate: Callable[[], Any] | property,
        **kwargs
    ) -> DataProperty:
        """
        Returns the cached property if it exists, and
        calculates and caches it otherwise. If not key is
        provided, it uses the method name as a key.
        """
        # NOTE: This method and the `_calculate_from_*` methods use `_self` instead
        # of `self` because `self` might be passed in kwargs (e.g., when
        # calculating a with a property).
        if isinstance(calculate, Callable):
            prop = _self._get_or_calculate_from_callable(
                key, calculate, **kwargs)
            return prop
        elif isinstance(calculate, property):
            calculate = calculate.fget
            prop = _self._get_or_calculate_from_callable(
                key, calculate, **kwargs)
            return prop

        raise ValueError(f"Calculate of type {type(calculate)} is unsupported")

    def get_or_calculate_from_chain(
        _self, *,
        calculate_chain: Sequence[Tuple[Callable[[], Any] | property, Mapping] | Callable[[], Any] | property],
    ) -> DataProperty:
        compound_key = []
        args = []
        for calculate_and_kwargs in calculate_chain:
            # Unwraps the entries if  they have specified kwargs
            if isinstance(calculate_and_kwargs, Tuple):
                calculate, kwargs = calculate_and_kwargs
            else:
                calculate = calculate_and_kwargs
                kwargs = {}
            
            # Translates properties into their `get` calls
            if isinstance(calculate, property):
                calculate = calculate.fget

            # Constructs the compound key.
            new_component = _self._to_key(calculate)
            compound_key.append(new_component)
            compound_key_str = ";".join(compound_key)

            # Resolves the property (from cache).
            if compound_key_str in _self._properties:
                prop = _self._properties[compound_key_str]
            else:
                prop = _self._calculate_from_callable(
                    compound_key_str, calculate, *args, **kwargs)
                
            # The output of the previous call is always the input
            # argument of the next, as is the case with normal method
            # chains.
            args = [prop.value]
        return prop

    @classmethod
    def build_from(cls, inherited: 'PropertyContainer') -> 'PropertyContainer':
        """
        Creates new `PropertyContainer` instance and inherits
        properties from previous.
        """
        new = cls()
        for key, value in inherited._properties.items():
            new._properties[key] = value
        return new
