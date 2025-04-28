from collections.abc import Mapping, Callable, Sequence
import logging

# TODO: Use TypeVar instead of Any?
from typing import Any, Tuple

from dille.rules.properties.property import DataProperty

logger = logging.getLogger(__name__)

DEFAULT_SUFFIX_DELIMITER = ":"
DEFAULT_COMPOUND_DELIMITER = ";"
DEFAULT_DELIMITER = "."


class PropertyContainer:
    """Contains all properties of a single dataset."""

    def __init__(
        self,
        delimiter: str = DEFAULT_DELIMITER,
        compound_delimiter: str = DEFAULT_COMPOUND_DELIMITER,
        suffix_delimiter: str = DEFAULT_SUFFIX_DELIMITER,
    ):
        self._delimiter = delimiter
        self._compound_delimiter = compound_delimiter
        self._suffix_delimiter = suffix_delimiter
        self._properties = dict()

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

    def get_from_terminal(self, target_key: str) -> Sequence:
        """
        Returns the candidate properties by looking at the terminal
        key of the property name.
        """
        candidates = list()
        for key, value in self._properties.items():
            key = key.split(self._suffix_delimiter)[-1]
            key = key.split(self._compound_delimiter)[-1]
            key = key.split(self._delimiter)[-1]
            if key != target_key:
                continue
            candidates.append(value)
        return candidates

    def set(self, key: str, value: DataProperty):
        self[key] = value

    def delete(self, key: str):
        if key in self._properties:
            del self._properties[key]

    def keys(self) -> Sequence[str]:
        keys = list(self._properties.keys())
        return keys

    def _to_key(self, callable: Callable) -> str:
        if isinstance(callable, Callable):
            pass
        elif isinstance(callable, property):
            callable = callable.fget
        else:
            # TODO: I don't know if this catch all is sufficient.
            callable = callable.__class__
        key = self._delimiter.join([callable.__module__, callable.__qualname__])
        return key

    def _to_complex_key(self, callables: Sequence[Callable]) -> str:
        components = [self._to_key(callable) for callable in callables]
        complex_key = self._compound_delimiter.join(components)
        return complex_key

    def _calculate_and_cache(_self, key: str, calculate: Callable[[], Any], *args, **kwargs) -> DataProperty:
        if isinstance(calculate, Callable):
            val = calculate(*args, **kwargs)
        elif isinstance(calculate, property):
            val = calculate.fget(*args, **kwargs)
        else:
            # TODO: I don't know if this catch all is sufficient either.
            val = calculate
        prop = DataProperty(name=key, value=val)
        _self[key] = prop
        return prop

    def _get_or_calculate_from_callable(_self, key: str | None, calculate: Callable[[], Any], **kwargs) -> DataProperty:
        """Calculates the data property by invoking the method."""
        if key is None:
            key = _self._to_key(calculate)

        if key in _self._properties:
            return _self._properties[key], key

        prop = _self._calculate_and_cache(key, calculate, **kwargs)
        return prop

    def get_or_calculate(
        _self, *, key_suffix: str | None = None, calculate: Callable[[], Any] | property, **kwargs
    ) -> DataProperty:
        """
        Returns the cached property if it exists, and
        calculates and caches it otherwise. If not key is
        provided, it uses the method name as a key.
        """
        chain = [(calculate, kwargs)]
        prop = _self.get_or_calculate_from_chain(key_suffix=key_suffix, calculate_chain=chain)
        return prop

    def get_or_calculate_from_chain(
        _self,
        *,
        key_suffix: str | None = None,
        calculate_chain: Sequence[Tuple[Callable[[], Any] | property, Mapping] | Callable[[], Any] | property],
    ) -> DataProperty:
        """
        Returns the cached property if it exists, and
        calculates and caches it otherwise using the chain
        of provided methods. This chain can be solitary
        methods, or can be a method together with a dictionary
        of keyword argumens.
        """
        # NOTE: This method and the `_calculate_from_*` methods use `_self` instead
        # of `self` because `self` might be passed in kwargs (e.g., when
        # calculating a with a property).
        if key_suffix is not None:
            results = _self.get_from_terminal(key_suffix)
            # TODO: We cannot assume that this sequence has length 1 in the long run.
            if len(results) > 0:
                return results[0]
        compound_key = []
        args = []
        for i, calculate_and_kwargs in enumerate(calculate_chain):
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
            compound_key_str = _self._compound_delimiter.join(compound_key)
            # TODO: Add the option/default setting to not cache intermediary results?
            # I feel like caching them incorectly is a source of bugs.
            if i == len(calculate_chain) - 1 and key_suffix is not None:
                compound_key_str = _self._suffix_delimiter.join([compound_key_str, key_suffix])

            # Resolves the property (from cache).
            if compound_key_str in _self._properties:
                prop = _self._properties[compound_key_str]
            else:
                prop = _self._calculate_and_cache(compound_key_str, calculate, *args, **kwargs)

            # The output of the previous call is always the input
            # argument of the next, as is the case with normal method
            # chains.
            args = [prop.value]
        return prop

    def inherit_from(self, inherited: "PropertyContainer"):
        """Copies all properties from the previous container."""
        for key, value in inherited._properties.items():
            self._properties[key] = value

    @classmethod
    def build_from(cls, inherited: "PropertyContainer") -> "PropertyContainer":
        """
        Creates new `PropertyContainer` instance and inherits
        properties from previous.
        """
        new = cls()
        new.inherit_from(inherited)
        return new
