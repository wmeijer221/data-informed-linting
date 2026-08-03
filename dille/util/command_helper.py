from typing import Any, Tuple, TypeVar
from collections.abc import Callable
import regex as re
import inspect

import logging

from dille.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CommandResolverException(DilleException):
    """
    Exception raised when the command resolver fails to resolve a key.
    """


class CommandHelper:
    """
    Implements support functionality for implementing a command pattern.
    Given a subject, it will look for all methods with a given prefix, allowing
    you call the method based on a key, omitting the hassle of finding the right
    method for the right key.
    """

    def __init__(
        self,
        subject: Any,
        # TODO: Set default prefix to `visit_` to make it consistent with `ASTWalker` and `NodeVisitor`
        command_prefix: str,
        command_resolver: Callable[[T], str] | None = None,
        pass_key_to_command: bool = False,
    ):
        self._subject = subject
        target_class = type(subject)
        self._command_prefix = command_prefix
        self._command_resolver = command_resolver
        self._pass_key_to_command = pass_key_to_command
        pattern = re.compile(command_prefix)
        self._methods = {
            name: method
            for name, method in inspect.getmembers(target_class, predicate=inspect.isfunction)
            if name in target_class.__dict__ and re.match(pattern, name)
        }
        logger.info(f"Loaded {len(self._methods)} methods in {target_class} with matching {self._command_prefix}")

    def __call__(self, command: str | T, **kwargs: Any) -> Any:
        res = self.call(command=command, **kwargs)
        return res

    def safe_call(self, command: str | T, **kwargs) -> Tuple[bool, Any]:
        """Calls the command if such a command exists, otherwise returns False."""
        try:
            method = self.get_command(command)
        except CommandResolverException:
            logger.warning(f'Command handler "{self._command_prefix}" does not exist for {command}')
            return False, None
        res = self._call_method(method, command, **kwargs)
        return True, res

    def call(self, command: str | T, **kwargs) -> Any:
        method = self.get_command(command)
        res = self._call_method(method, command, **kwargs)
        return res

    def get_command(self, command: str | T) -> Callable:
        if self._command_resolver is not None:
            command = self._resolve_key(command)
        if command not in self._methods:
            raise CommandResolverException("Could not find command", command)
        method = self._methods[command]
        return method

    def _call_method(self, method: Callable, command, **kwargs):
        if self._pass_key_to_command:
            res = method(self._subject, command, **kwargs)
        else:
            res = method(self._subject, **kwargs)
        return res

    def _resolve_key(self, key: T) -> str:
        """
        Resolves the key to a method name.
        """
        try:
            key = self._command_resolver(key)
        except Exception as ex:
            raise CommandResolverException("Failed resolving command key", key, ex)
        return key
