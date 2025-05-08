from typing import Any, Tuple
from collections.abc import Callable
import regex as re
import inspect

import logging

logger = logging.getLogger(__name__)


class PatternedMethodCaller:
    """
    Allows you to implement classes that uses template methods, such that you
    can indirectly call a method based on a key.
    """
    def __init__(
        self,
        subject: Any,
        method_pattern: str,
        key_resolver: Callable[[Any],  str] | None = None
    ):
        self._subject = subject
        target_class = type(subject)
        self._method_pattern = method_pattern
        self._key_resolver = key_resolver
        pattern = re.compile(method_pattern)
        self._methods = {
            name: method
            for name, method in inspect.getmembers(target_class, predicate=inspect.isfunction)
            if name in target_class.__dict__ and re.match(pattern, name)
        }
        logger.info(
            f"Loaded {len(self._methods)} methods in {target_class} with matching {self._method_pattern}")

    def safe_call_from_key(self, *, key: str | Any, **kwargs) -> Tuple[bool, Any]:
        try:
            method = self.get_method(key)
        except KeyError:
            return False, None
        res = method(self._subject, **kwargs)
        return True, res

    def call_from_key(self, *, key: str | Any, **kwargs) -> Any:
        method = self.get_method(key)
        res = method(self._subject, **kwargs)
        return res

    def get_method(self, key: str | Any) -> Callable:
        if self._key_resolver is not None:
            key = self._key_resolver(key)
        method = self._methods[key]
        return method
