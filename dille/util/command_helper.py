import inspect
import logging
from collections.abc import Callable
from typing import Any, Optional, Tuple

import regex as re

from dille.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)


class CommandResolverException(DilleException):
    """
    Exception raised when the command resolver fails to resolve a key.
    """


class CommandHelper[TCommand, TReturn]:
    """
    Implements support functionality for implementing a command pattern.
    Given a subject, it will look for all methods with a given prefix, allowing
    you call the method based on a key, omitting the hassle of finding the right
    method for the right key.
    """

    def __init__(
        self,
        *,
        invoker: Optional[Any] = None,
        command_prefix: str = 'invoke_',
        command_resolver: Callable[[TCommand], str] | None = None,
        pass_command_to_invoker: bool = False,
    ):
        self._invoker = invoker if invoker is not None else self
        self._command_prefix = command_prefix
        self._command_resolver = command_resolver
        self._pass_command_to_invoker = pass_command_to_invoker
        self._load_commands()

    def __call__(self, command: TCommand, **kwargs: Any) -> TReturn:
        res = self.invoke_command(command=command, **kwargs)
        return res

    def safe_invoke_command(self, command: TCommand, **kwargs) -> Tuple[bool, TReturn | None]:
        """Calls the command if such a command exists, otherwise returns False."""
        command_key, command_exists = self._command_exists(command)
        if not command_exists:
            return False, None
        method = self._get_command_resolver_method_from_key(command_key)
        res = self._invoke_command(method, command, **kwargs)
        return True, res

    def invoke_command(self, command: TCommand, **kwargs) -> TReturn:
        method = self.get_resolver_method(command)
        res = self._invoke_command(method, command, **kwargs)
        return res

    def get_resolver_method(self, command: TCommand) -> Callable:
        command_key, exists = self._command_exists(command)
        if not exists:
            raise CommandResolverException("Could not find command", command)
        method = self._get_command_resolver_method_from_key(command_key)
        return method

    def command_exists(self, command: TCommand) -> bool:
        _, exists = self._command_exists(command)
        return exists

    def _load_commands(self):
        target_class = type(self._invoker)
        pattern = re.compile(self._command_prefix)
        self._methods = {
            name: method
            for name, method in inspect.getmembers(target_class, predicate=inspect.isfunction)
            if name in target_class.__dict__ and re.match(pattern, name)
        }
        logger.debug(f"Loaded {len(self._methods)} methods in {target_class} with matching {self._command_prefix}")

    def _get_command_resolver_method_from_key(self, command_key: str) -> Callable:
        resolver_method = self._methods[command_key]
        return resolver_method

    def _command_exists(self, command: TCommand) -> Tuple[str, bool]:
        if self._command_resolver is not None:
            command_ = self._resolve_key(command)
        else:
            command_ = command
        if not isinstance(command_, str):
            raise DilleException(f'Expected command to be string after resolution, but received', command)
        key = f'{self._command_prefix}{command_}'
        exists = key in self._methods
        return key, exists

    def _invoke_command(self, invoker_method: Callable, command: TCommand, **kwargs) -> TReturn:
        if self._pass_command_to_invoker:
            res = invoker_method(self._invoker, command, **kwargs)
        else:
            res = invoker_method(self._invoker, **kwargs)
        return res

    def _resolve_key(self, command: TCommand) -> str:
        """
        Resolves the key to a method name.
        """
        assert self._command_resolver is not None
        try:
            resolved_key = self._command_resolver(command)
        except Exception as ex:
            raise CommandResolverException("Failed resolving command", command, ex)
        return resolved_key
