from collections.abc import Mapping
import sys

_DATA_TYPE_KEY = "__data_type"


def _is_private(name: str) -> bool:
    is_priv = name.startswith("_")
    return is_priv


class ObjectProxy:
    """
    Object that serializes the object passed into it and attempts to mimic its interface,
    such that any attribute called on the object _should_ be equivalent to the original.
    """

    def __init__(self, *, obj: object | None = None, data: Mapping | None = None, max_depth: int = -1, _depth: int = 0):
        assert (obj is None) != (
            data is None), 'You must set either one of `obj` and `data`.'
        if max_depth <= 0:
            max_depth = sys.getrecursionlimit()
        self._max_depth = max_depth
        self._depth = _depth
        if obj is not None:
            self._data = self._serialize(obj)
        else:
            self._data = self._wrap_dict(data)

    def _serialize(self, obj):
        result = {}
        obj_type = obj.__class__
        result[_DATA_TYPE_KEY] = f'{obj_type.__module__}.{obj_type.__qualname__}'
        if self._depth >= self._max_depth:
            # We need to limit recursion as it generally doesn't add anything,
            # and causes breaks when dealing with nested attributes/properties.
            return result
        for attr in dir(obj):
            # We ignore private entries.
            if _is_private(attr):
                continue
            try:
                # We ignore any attribute we can't deal with
                # (e.g., when they require an uninstalled module)
                value = getattr(obj, attr)
            except Exception:
                continue
            # We ignore methods.
            if callable(value):
                continue
            result[attr] = self._wrap(value)
        return result

    def _wrap(self, value):
        if isinstance(value, dict) and _DATA_TYPE_KEY in value:
            return ObjectProxy(data=value, max_depth=self._max_depth, _depth=self._depth+1)
        elif hasattr(value, '__dict__'):
            return ObjectProxy(obj=value, max_depth=self._max_depth, _depth=self._depth+1)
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
            raise AttributeError(
                f"Access to private attribute '{name}' is not allowed.")
        try:
            return self._data[name]
        except KeyError:
            # Raising the key error would be confusing and incompatible with
            # the semantics of the __getattr__ method.
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute '{name}'")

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
