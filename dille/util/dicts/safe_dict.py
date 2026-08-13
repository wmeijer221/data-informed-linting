from typing import Any, Callable, Dict, Generic, List, Optional, Type, TypeVar

_KT = TypeVar("_KT")
_VT = TypeVar("_VT")

DefaultValue = Type[_VT] | Callable[..., _VT] | _VT


class SafeDict(dict, Generic[_KT, _VT]):
    """
    Standard dictionary data structure that adds
    a default value to a key if it doesn't exist yet.
    This is greatly helpful when preventing boilerplate
    code that adds defaults.
    """

    def __init__(
        self,
        default_value: DefaultValue,
        default_value_constructor_args: Optional[List[Any]] = None,
        default_value_constructor_kwargs: Optional[Dict[str, Any]] = None,
        initial_mapping: Optional[Dict[_KT, _VT]] = None,
        delete_when_default: bool = False,
        *args,
        **kwargs,
    ):
        """
        :param default_value: the default value for entries.
        If this is a ``type``, it will call said type's constructor, and if it's callable, it will call it.
        :param default_value_constructor_args: The constructor arguments for the default value.
        Only relevant if its constructor is called or the default value is callable.
        :param default_value_constructor_kwargs: Named constructor arguments for the default value.
        Only relevant if its constructor is called.
        :param map: Can be set to come with a pre-filled mapping.
        :param *args, **kwargs: Constructor arguments for the inner datastructure of the dictionary.
        These can be anything that can be passed to the constructor of a ``dict``.
        :param delete_when_default: Deletes entries whenever they are equal to the default value to preserve memory.
        Only use this when you don't intend to use the len() as this might be misleading. This is only set when the
        default value is not a ``callable`` or a ``type``.
        """

        if initial_mapping is not None:
            super().__init__(initial_mapping)

        self._default_value: Any = default_value
        self._delete_when_default: bool = delete_when_default

        # Sets default constructor arguments.
        self._default_value_constructor_args: List[Any] = default_value_constructor_args or list()
        self._default_value_constructor_kwargs: Dict[str, Any] = default_value_constructor_kwargs or dict()

        # Builds default value method.
        self._default_value_method = self._build_default_value_method(self._default_value)

        super().__init__(*args, **kwargs)

        # Tests the default value method to ensure this is yielded.
        try:
            self._get_default_value()
        except Exception as ex:
            raise ValueError("Default is invalid") from ex

    def _build_default_value_method(self, default_value: DefaultValue) -> Callable[..., _VT]:
        """Simple factory method for supported default value types."""
        if isinstance(default_value, type):
            self._delete_when_default = False
            return _get_default_from_type
        elif isinstance(default_value, Callable):
            return _get_default_from_callable
        else:
            return _get_default_from_primitive

    def _get_default_value(self) -> _VT:
        """Returns the default value."""
        default = self._default_value_method(
            self._default_value,
            *self._default_value_constructor_args,
            **self._default_value_constructor_kwargs,
        )
        return default

    def __getitem__(self, key: _KT) -> _VT:
        if key not in self:
            value = self._get_default_value()
            super().__setitem__(key, value)
        return super().__getitem__(key)

    def __setitem__(self, key: _KT, value: _VT) -> None:
        if self._delete_when_default and value == self._default_value:
            if key in self:
                super().__delitem__(key)
        else:
            super().__setitem__(key, value)


def _get_default_from_primitive(default: _VT, *args, **kwargs) -> _VT:
    """Returns the value."""
    return default


def _get_default_from_callable(default: Callable[..., _VT], *args, **kwargs) -> _VT:
    """Calls the value."""
    value = default(*args, **kwargs)
    return value


def _get_default_from_type(default: Type[_VT], *args, **kwargs) -> _VT:
    """Creates new instance of the value."""
    value = default(*args, **kwargs)
    return value
