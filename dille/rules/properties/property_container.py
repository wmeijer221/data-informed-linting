from collections.abc import Mapping, Callable, Sequence
import logging
# TODO: Use TypeVar instead of Any?
from typing import Any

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

    def _calculate_from_callable(
        _self, key: str | None,
        calculate: Callable[[], Any],
        **kwargs
    ) -> DataProperty:
        """Calculates the data property by invoking the method."""
        if key is None:
            key = f'{calculate.__module__}.{calculate.__qualname__}'

        val = calculate(**kwargs)
        prop = DataProperty(name=key, value=val, granularity="")
        _self[key] = prop
        return prop

    # def _calculate_from_property(
    #     _self, key: str | None,
    #     calculate: property,
    #     **kwargs
    # ) -> DataProperty:
    #     """
    #     Calculates the data property (our kind) from an object
    #     property (the OOP kind).
    #     """
    #     calculate = calculate.fget
    #     return _self._calculate_from_callable(key, calculate)

    #     if key is None:
    #         key = f'{calculate.__module__}.{calculate.__qualname__}'

    #     val = calculate(**kwargs)
    #     prop = DataProperty(name=key, value=val, granularity="")
    #     _self[key] = prop
    #     return prop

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
        if key in _self._properties:
            return _self[key]
        elif isinstance(calculate, Callable):
            return _self._calculate_from_callable(key, calculate, **kwargs)
        elif isinstance(calculate, property):
            calculate = calculate.fget
            return _self._calculate_from_callable(key, calculate, **kwargs)
            # return _self._calculate_from_property(key, calculate, **kwargs)

        raise ValueError(f"Calculate of type {type(calculate)} is unsupported")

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
