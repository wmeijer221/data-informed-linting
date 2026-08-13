import logging
import sys
from collections.abc import Mapping, Set
from typing import Any, Type

from dille.exceptions.dille_exception import DilleException

_DATA_TYPE_KEY = "__data_type"
_PROXY_TYPE_KEY = "__proxy_type"


logger = logging.getLogger(__name__)


def _is_private(name: str) -> bool:
    if not isinstance(name, str):
        return False
    is_priv = name.startswith("_")
    return is_priv


class ObjectProxySerializationException(DilleException):
    pass


class ObjectProxy:
    """
    Object that serializes the object passed into it and attempts to mimic its interface,
    such that any attribute called on the object _should_ be equivalent to the original.
    """

    # TODO: Look at `pandas.DataFrame.asdict()`. Apparently that's the `pandas` native way to deal with this.

    def __init__(self, *, obj: object | None = None, data: Mapping | None = None, max_depth: int = -1, _depth: int = 0):
        if (obj is None) == (data is None):
            raise DilleException("You must set either one of `obj` and `data`.")
        if max_depth <= 0:
            max_depth = sys.getrecursionlimit()
        self._max_depth = max_depth
        self._depth = _depth
        self._setup()
        if obj is not None:
            self._data = self._serialize(obj)
        else:
            self._data = self._wrap_dict(data)

    def _setup(self):
        pass

    def _serialize(self, obj):
        result = dict()
        obj_type = obj.__class__
        result[_DATA_TYPE_KEY] = f"{obj_type.__module__}.{obj_type.__qualname__}"
        result[_PROXY_TYPE_KEY] = f"{self.__class__.__module__}.{self.__class__.__qualname__}"
        if self._depth >= self._max_depth:
            # We need to limit recursion as it generally doesn't add anything,
            # and causes breaks when dealing with nested attributes/properties.
            return result
        for attr in dir(obj):
            self._handle_attribute(obj, attr, result)
        return result

    def _handle_attribute(self, obj: Any, attr: str, result: dict):
        try:
            # We ignore private entries.
            if _is_private(attr):
                return
            try:
                value = getattr(obj, attr)
            except Exception:
                # We ignore any attribute we can't deal with
                # (e.g., when they require an uninstalled module)
                return
            # We ignore methods.
            if callable(value):
                return
            result[attr] = self._wrap(value)
        except Exception as ex:
            raise ObjectProxySerializationException("Could not serialize attribute", attr) from ex

    def _get_object_proxy_type(self, value) -> Type:
        return self.__class__

    def _wrap(self, value):
        ObjectProxyType = self._get_object_proxy_type(value)
        if isinstance(value, dict) and _DATA_TYPE_KEY in value:
            return ObjectProxyType(data=value, max_depth=self._max_depth, _depth=self._depth + 1)
        elif hasattr(value, "__dict__"):
            return ObjectProxyType(obj=value, max_depth=self._max_depth, _depth=self._depth + 1)
        return value

    def _wrap_dict(self, data):
        wrapped = dict()
        for key, value in data.items():
            if _is_private(key):
                continue
            wrapped[key] = self._wrap(value)
        if _DATA_TYPE_KEY in data:
            wrapped[_DATA_TYPE_KEY] = data[_DATA_TYPE_KEY]
        return wrapped

    def __getattr__(self, name):
        if _is_private(name):
            raise AttributeError(f"Access to private attribute '{name}' is not allowed.")
        try:
            return self._data[name]
        except KeyError as ex:
            # Raising the key error would be confusing and incompatible with
            # the semantics of the __getattr__ method.
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'") from ex

    def __getitem__(self, key: str):
        if _is_private(key):
            raise KeyError(f"Access to private key '{key}' is not allowed.")
        return self._data[key]

    def to_dict(self):
        def unwrap(value):
            if isinstance(value, ObjectProxy):
                return value.to_dict()
            return value

        data = {key: unwrap(value) for key, value in self._data.items()}
        return data

    def keys(self):
        # TODO: add other standard dictionary methods?
        keys = [key for key in self._data.keys() if not _is_private(key)]
        return keys


class FilteredObjectProxy(ObjectProxy):
    """
    Helper class that allows you to filter specific attributes.
    """

    def _handle_attribute(self, obj, attr, result):
        if not isinstance(self._blacklist, Set):
            raise ValueError("_blacklist must be set. Forgot to set it in subclass?")
        if attr in self._blacklist:
            return
        return super()._handle_attribute(obj, attr, result)

    def _setup(self):
        self._blacklist = None


def to_proxy_if_proxiable(dict_: dict) -> Any | ObjectProxy:
    """
    Attempts to wrap a previously serialized object as
    a proxy if it is a proxyable object. If it's not
    proxyable, we'll return the object itself.
    """
    if isinstance(dict_, dict) and _PROXY_TYPE_KEY in dict_:
        return ObjectProxy(data=dict_)
    return dict_
